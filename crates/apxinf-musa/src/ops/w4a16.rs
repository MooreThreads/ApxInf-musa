//! W4A16 linear: vectorized G16 decode to BF16 scratch followed by MuBLAS BF16 GEMM.
//! Language MLP and Vision use the same original G16 symmetric quantization.

use crate::{MusaBuffer, MusaContext};
use apxinf_core::{DType, Error, Result, Tensor};

pub struct W4A16WeightView<'a> {
    pub packed: &'a MusaBuffer,
    pub scales: &'a Tensor,
    pub k: usize,
    pub n: usize,
    pub group_size: usize,
}

pub fn linear(
    ctx: &MusaContext,
    a: &Tensor,
    w: W4A16WeightView<'_>,
    out: &mut Tensor,
) -> Result<()> {
    let dims = a.shape().dims();
    let group = w.group_size;
    if group == 0 {
        return Err(Error::Other("W4 group size must be non-zero".into()));
    }
    let kp =
        w.k.checked_add(group - 1)
            .ok_or_else(|| Error::Other("W4 K overflow".into()))?
            / group
            * group;
    if dims.len() != 2
        || dims[1] != w.k
        || a.dtype() != DType::BF16
        || out.dtype() != DType::BF16
        || out.shape().dims() != [dims[0], w.n]
    {
        return Err(Error::Other("W4A16 shape/dtype mismatch".into()));
    }
    if a.device() != apxinf_core::Device::Musa(ctx.device_id())
        || out.device() != a.device()
        || w.scales.device() != a.device()
    {
        return Err(Error::Other(
            "W4 tensors must belong to the context device".into(),
        ));
    }
    #[cfg(apxinf_musa_available)]
    {
        let aa = MusaBuffer::from_tensor(a).map_err(Error::Other)?;
        let ss = MusaBuffer::from_tensor(w.scales).map_err(Error::Other)?;
        let cc = MusaBuffer::from_tensor(out).map_err(Error::Other)?;
        // Fused path: the weight is already in kernel-specific packed layout with a
        // `[k/16][n]` scale plane, so the decode pass disappears entirely.
        let down_fused = group == 16 && (w.n, w.k) == (2048, 16384);
        if std::env::var_os("APXINF_W4_FUSED").is_some()
            && group == 16 && (down_fused || (w.n, w.k) == (32768, 2048))
        {
            let groups = kp / group;
            if w.scales.dtype() != DType::BF16 || w.scales.shape().dims() != [groups, w.n] {
                return Err(Error::Other("fused W4 scale plane mismatch".into()));
            }
            if w.packed.len() < w.n * (kp / 2) || w.packed.device() != ctx.device_id() {
                return Err(Error::Other("fused W4 packed storage mismatch".into()));
            }
            let launch = |offset: usize, rows: usize, id| -> Result<()> {
                if rows == 0 {return Ok(());}
                unsafe { crate::ffi::mubin::check_asm_gemm(crate::ffi::mubin::apxinf_musa_asm_gemm_plan_w4(
                    (aa.ptr() as *const u8).add(offset*w.k*2).cast(), w.packed.ptr(), ss.ptr(),
                    (cc.ptr() as *mut u8).add(offset*w.n*2).cast(),rows as i32,w.n as i32,w.k as i32,id,ctx.stream().handle()),"w4a16 fused gemm").map_err(Error::Other) }
            };
            let tail = dims[0] % 256;
            let body = dims[0] - tail;
            // The tail and body write disjoint rows. Both consume the full K dimension.
            let (tail_id, body_id) = if down_fused { (20, 19) } else if tail <= 32 {
                (23, 21)
            } else { (22, 21) };
            launch(body, tail, tail_id)?;
            launch(0, body, body_id)?;
            return Ok(());
        }
        let groups = kp / group;
        // `[groups][n]` means the weight is k-major, which the expand decoder
        // consumes directly; `[n][groups]` keeps the n-major transpose decoder.
        let kmajor = w.scales.dtype() == DType::BF16 && w.scales.shape().dims() == [groups, w.n];
        if !kmajor && (w.scales.dtype() != DType::BF16 || w.scales.shape().dims() != [w.n, groups])
        {
            return Err(Error::Other("W4A16 shape/dtype mismatch".into()));
        }
        if w.packed.len()
            < w.n
                .checked_mul(kp / 2)
                .ok_or_else(|| Error::Other("W4 byte size overflow".into()))?
            || w.packed.device() != ctx.device_id()
        {
            return Err(Error::Other(
                "W4 packed storage size/device mismatch".into(),
            ));
        }
        // The decode kernels depend on the weight shape; the BF16 GEMM accepts
        // The vectorized G16 decoder accepts the actual number of Vision or language rows.
        if !native_shape(dims[0], w.n, w.k, group) {
            return Err(Error::Other(format!(
                "unsupported native W4A16 shape {}x{}x{} (group {})",
                dims[0], w.n, w.k, group
            )));
        }
        crate::workspace::note_shape(crate::workspace::OperationShape::Gemm {
            m: dims[0],
            n: w.n,
            k: w.k,
        })?;
        let s1 = ctx.stream().handle();
        let decode = |weight: w4_pipe::Weight,
                      slot: usize,
                      stream: *mut core::ffi::c_void|
         -> Result<()> {
            let buffer = crate::workspace::w4_session_buffer_slot(ctx, weight.n, weight.k, slot)?;
            unsafe {
                let packed = weight.packed as *const core::ffi::c_void;
                let scales = weight.scales as *const core::ffi::c_void;
                let rc = if kmajor {
                    crate::ffi::custom::apxinf_musa_w4_decode_expand(
                        packed,
                        scales,
                        buffer.ptr(),
                        weight.n as i32,
                        weight.k as i32,
                        stream,
                    )
                } else {
                    crate::ffi::custom::apxinf_musa_w4_decode_kn(
                        packed,
                        scales,
                        buffer.ptr(),
                        weight.n as i32,
                        weight.k as i32,
                        stream,
                    )
                };
                crate::ffi::check_runtime(rc).map_err(Error::Other)
            }
        };
        if std::env::var("APXINF_W4_DECODE_PROFILE").as_deref() == Ok("1") {
            let current = w4_pipe::Weight {
                packed: w.packed.ptr() as usize,
                scales: ss.ptr() as usize,
                n: w.n,
                k: w.k,
            };
            profile_decode::note(s1, current, &decode);
        }
        let slot = if std::env::var_os("APXINF_W4_SKIP_DECODE").is_none() {
            let current = w4_pipe::Weight {
                packed: w.packed.ptr() as usize,
                scales: ss.ptr() as usize,
                n: w.n,
                k: w.k,
            };
            let piped = crate::workspace::w4_pipeline_enabled()
                && crate::workspace::w4_scratch_slots() >= 2
                && w4_pipe::enable(s1);
            if piped {
                w4_pipe::prepare(s1, current, &decode)?
            } else {
                decode(current, 0, s1)?;
                0
            }
        } else {
            0
        };
        let scratch = crate::workspace::w4_session_buffer_slot(ctx, w.n, w.k, slot)?;
        unsafe {
            if std::env::var_os("APXINF_W4_SKIP_GEMM").is_some() {
                return Ok(());
            }
            let asm_kernel = if std::env::var_os("APXINF_W4_ASM_GEMM").is_some() {
                asm_kernel_id(dims[0], w.n, w.k).filter(|kernel| *kernel > 0)
            } else {
                None
            };
            if let Some(kernel_id) = asm_kernel {
                if std::env::var_os("APXINF_W4_ASM_GEMM_LOG").is_some() {
                    eprintln!(
                        "w4a16 asm gemm m={} n={} k={} kernel={}",
                        dims[0], w.n, w.k, kernel_id
                    );
                }
                // Ragged-m tail: the token count leaves at most one warp row over
                // a 128-row tile, so the last tile runs 128 (or 256) rows of MMA
                // for ~10 live rows. Split it into full tiles plus a 32-row
                // kernel; the tile row costs one full B pass either way, and
                // both launches write disjoint C rows, so live rows are
                // unchanged.
                let m0 = dims[0];
                // Down-projection (2048x16384) measured optimum: kid9
                // (Nn256_256x128) over a 256-aligned main block plus a 32-row
                // kernel tail. At m=522 that is 512 rows in two tiles (3.05 ms)
                // and a 10-row tail at one B pass on kid8 (0.82 ms), versus
                // kid6's ragged 128-row fifth tile (4.39 ms whole). gate_up
                // (32768x2048) is neutral, so it keeps its whole-tile path.
                let down = matches!((w.n, w.k), (2048, 16384) | (32768, 2048));
                let main_kernel = if down { 9 } else { kernel_id };
                let tail = if down { m0 % 256 } else { m0 % 128 };
                let split = (down && m0 > 256 && tail > 0 && tail <= 32)
                    || (std::env::var_os("APXINF_M_TAIL_SPLIT").is_some()
                        && m0 > 128
                        && tail > 0
                        && tail <= 32);
                let parts: [(usize, usize); 2] = if split {
                    [(m0 - tail, 0), (tail, m0 - tail)]
                } else {
                    [(m0, 0), (0, 0)]
                };
                let count = if split { 2 } else { 1 };
                for &(rows, offset) in parts[..count].iter() {
                    let a_row = (aa.ptr() as *mut u8).add(offset * w.k * 2);
                    let c_row = (cc.ptr() as *mut u8).add(offset * w.n * 2);
                    let kernel = if offset == 0 { main_kernel } else { 8 };
                    crate::ffi::mubin::check_asm_gemm(
                        crate::ffi::mubin::apxinf_musa_asm_gemm_plan(
                            a_row as *mut std::ffi::c_void,
                            scratch.ptr(),
                            c_row as *mut std::ffi::c_void,
                            rows as i32,
                            w.n as i32,
                            w.k as i32,
                            0, // Arch::Mp22
                            0, // Precision::Bf16
                            1, // Layout::Nn: the KN scratch is [k][n] row-major
                            kernel,
                            ctx.stream().handle(),
                        ),
                        "w4a16 asm bf16 gemm",
                    )
                    .map_err(Error::Other)?;
                }
            } else {
                crate::ffi::mublas::check_mublas(crate::ffi::mublas::apxinf_musa_bf16_gemm(
                    aa.ptr(),
                    scratch.ptr(),
                    cc.ptr(),
                    dims[0] as i32,
                    w.n as i32,
                    w.k as i32,
                    1.,
                    ctx.stream().handle(),
                ))
                .map_err(Error::Other)?;
            }
        }
        Ok(())
    }
    #[cfg(not(apxinf_musa_available))]
    {
        let _ = (ctx, w, kp);
        Err(Error::Other("W4A16 requires a native MUSA build".into()))
    }
}

/// Measured MP22 kernel for the `[k][n]` KN scratch of each W4A16 weight.
/// The decode writes the same layout as the `Nn` kernels, so those apply; the
/// rest keep muBLAS (notably `(1152, 4304)`, whose K misses the 32 alignment).
/// Optional runtime override for a W4A16 asm-GEMM tile choice.
fn kid_override(name: &str) -> Option<i32> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .filter(|v| (0..=15).contains(v))
}

fn asm_kernel_id(m: usize, n: usize, k: usize) -> Option<i32> {
    if crate::MUSA_ARCH != "mp_22" || m == 0 || m > 1024 || k % 32 != 0 {
        return None;
    }
    Some(match (n, k) {
        (32768, 2048) => kid_override("APXINF_W4_GATE_KID").unwrap_or(14),
        (2048, 16384) => kid_override("APXINF_W4_DOWN_KID").unwrap_or(6),
        (2560, 2048) => kid_override("APXINF_W4_QKV_KID").unwrap_or(12),
        (2048, 2048) => kid_override("APXINF_W4_O_KID").unwrap_or(0),
        (3456, 1152) => 12,  // Nn128_128x128WideMFast (0.4914 vs 0.4972 on kid9)
        (1152, 1152) => 7,   // Nn128_128x64 (0.1760 vs 0.1844 on kid6)
        (4304, 1152) => 12,  // Nn128_128x128WideMFast
        (4320, 1152) => 12,  // Nn128_128x128WideMFast (padded vision fc1)
        (1152, 4320) => 12,  // Nn128_128x128WideMFast (padded vision fc2)
        _ => return None,
    })
}

fn native_shape(m: usize, n: usize, k: usize, group: usize) -> bool {
    group == 16
        && (1..=i32::MAX as usize).contains(&m)
        && matches!(
            (n, k),
            (32768, 2048)
                | (2048, 16384)
                | (3456, 1152)
                | (1152, 1152)
                | (4304, 1152)
                | (1152, 4304)
                | (4320, 1152)
                | (1152, 4320)
        )
}

#[cfg(test)]
mod tests {
    use super::native_shape;
    #[test]
    fn native_shapes_follow_weight_layout_not_prompt_length() {
        for m in [522, 565, 576] {
            assert!(native_shape(m, 32768, 2048, 16));
            assert!(native_shape(m, 2048, 16384, 16));
        }
        assert!(native_shape(512, 3456, 1152, 16));
        for (n, k) in [(3456, 1152), (1152, 1152), (4304, 1152), (1152, 4304)] {
            for m in [256, 512, 768] {
                assert!(native_shape(m, n, k, 16));
            }
            assert!(!native_shape(0, n, k, 16));
            assert!(!native_shape(i32::MAX as usize + 1, n, k, 16));
        }
        assert!(!native_shape(512, 3456, 1152, 128));
        assert!(!native_shape(0, 3456, 1152, 16));
    }
}

mod stream_ev {
    use core::ffi::c_void;
    extern "C" {
        pub fn musaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
        pub fn musaEventCreate(event: *mut *mut c_void) -> i32;
        pub fn musaStreamCreate(stream: *mut *mut c_void) -> i32;
        pub fn musaStreamWaitEvent(stream: *mut c_void, event: *mut c_void) -> i32;
    }
}

/// Ping-pong decode: a second stream decodes the next weight of the traversal
/// while the current GEMM runs.
///
/// The decode of a slot cannot be enqueued before the call that consumes it, or
/// it would serialize behind the previous GEMM, so the traversal order is
/// recorded on the first pass and the replay issues each decode one weight
/// early.  Two events per slot carry the hand-off: the fork record is taken on
/// the main stream (so the decode never overwrites a slot the previous GEMM is
/// still reading) and `dq_done` comes back from the decode stream.
mod w4_pipe {
    use core::ffi::c_void;
    use std::cell::RefCell;
    use apxinf_core::{Error, Result};
    use super::stream_ev;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct Weight {
        pub packed: usize,
        pub scales: usize,
        pub n: usize,
        pub k: usize,
    }

    struct Pipe {
        stream: *mut c_void,
        fork: *mut c_void,
        dq_done: [*mut c_void; 2],
        seq: Vec<Weight>,
        frozen: bool,
        cursor: usize,
    }

    thread_local! {
        static STATE: RefCell<Option<Pipe>> = RefCell::new(None);
    }

    fn with<T>(f: impl FnOnce(&mut Pipe) -> T) -> Option<T> {
        STATE.with(|cell| cell.borrow_mut().as_mut().map(f))
    }

    /// Create the stream and events before anything is captured: the runtime
    /// refuses both inside capture, where the caller then stays serial.
    pub fn enable(s1: *mut c_void) -> bool {
        STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            if state.is_some() {
                return true;
            }
            if crate::workspace::is_capturing() {
                return false;
            }
            let logging = std::env::var("APXINF_W4_PIPE_LOG").as_deref() == Ok("1");
            if logging {
                eprintln!(
                    "w4_pipe: create stream capturing={}",
                    crate::workspace::is_capturing()
                );
            }
            let mut stream = std::ptr::null_mut();
            if unsafe { stream_ev::musaStreamCreate(&mut stream) } != 0 {
                return false;
            }
            let mut fork = std::ptr::null_mut();
            if unsafe { stream_ev::musaEventCreate(&mut fork) } != 0 {
                return false;
            }
            let mut dq = [std::ptr::null_mut::<c_void>(); 2];
            for event in dq.iter_mut() {
                if unsafe { stream_ev::musaEventCreate(event) } != 0 {
                    return false;
                }
            }
            *state = Some(Pipe { stream, fork, dq_done: dq, seq: Vec::new(), frozen: false, cursor: 0 });
            true
        })
    }

    /// Order the decode of `cur` and prefetch the next weight of the recorded
    /// traversal. Returns the scratch slot `cur` was decoded into.
    pub fn prepare(
        s1: *mut c_void,
        cur: Weight,
        decode: &dyn Fn(Weight, usize, *mut c_void) -> Result<()>,
    ) -> Result<usize> {
        let outcome = with(|p| -> Result<usize> {
            if !p.frozen {
                if p.cursor > 0 && cur == p.seq[0] {
                    // The order is complete: replay it from the start.
                    p.frozen = true;
                    p.cursor = 0;
                } else {
                    let slot = p.cursor & 1;
                    decode(cur, slot, s1)?;
                    p.seq.push(cur);
                    p.cursor += 1;
                    return Ok(slot);
                }
            }
            {
                use std::sync::atomic::{AtomicUsize, Ordering};
                static CALLS: AtomicUsize = AtomicUsize::new(0);
                if std::env::var("APXINF_W4_PIPE_LOG").as_deref() == Ok("1") {
                    let n = CALLS.fetch_add(1, Ordering::Relaxed);
                    if n < 4 || n % 64 == 0 {
                        eprintln!(
                            "w4_pipe: call {} frozen={} cursor={} seq={} capturing={}",
                            n,
                            p.frozen,
                            p.cursor,
                            p.seq.len(),
                            crate::workspace::is_capturing()
                        );
                    }
                }
            }
            let idx = if p.cursor < p.seq.len() && p.seq[p.cursor] == cur {
                p.cursor
            } else {
                match p.seq.iter().position(|weight| *weight == cur) {
                    Some(found) => found,
                    None => {
                        // A traversal that does not follow the recorded order
                        // cannot be pipelined; record it again instead.
                        p.frozen = false;
                        p.seq.clear();
                        p.seq.push(cur);
                        p.cursor = 1;
                        decode(cur, 0, s1)?;
                        return Ok(0);
                    }
                }
            };
            let slot = idx & 1;
            unsafe {
                stream_ev::musaEventRecord(p.fork, s1);
                stream_ev::musaStreamWaitEvent(p.stream, p.fork);
            }
            if idx == 0 {
                decode(cur, slot, s1)?;
                unsafe { stream_ev::musaEventRecord(p.dq_done[slot], s1); }
            }
            if idx + 1 < p.seq.len() {
                let next_slot = (idx + 1) & 1;
                decode(p.seq[idx + 1], next_slot, p.stream)?;
                unsafe { stream_ev::musaEventRecord(p.dq_done[next_slot], p.stream); }
            }
            unsafe { stream_ev::musaStreamWaitEvent(s1, p.dq_done[slot]); }
            p.cursor = idx + 1;
            Ok(slot)
        });
        outcome.unwrap_or_else(|| Err(Error::Other("W4 pipeline state is not initialised".into())))
    }
}

/// Decode cost per distinct weight shape, measured on the real kernel and
/// scratch. Only runs with `APXINF_W4_DECODE_PROFILE=1`, which the benchmark
/// uses for a single discarded warmup call.
mod profile_decode {
    use core::ffi::c_void;
    use std::ffi::c_int;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    extern "C" {
        fn musaDeviceSynchronize() -> c_int;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Key {
        n: usize,
        k: usize,
    }

    fn seen() -> &'static Mutex<Vec<Key>> {
        static SEEN: OnceLock<Mutex<Vec<Key>>> = OnceLock::new();
        SEEN.get_or_init(|| Mutex::new(Vec::new()))
    }

    fn totals() -> &'static Mutex<(usize, f64)> {
        static TOTALS: OnceLock<Mutex<(usize, f64)>> = OnceLock::new();
        TOTALS.get_or_init(|| Mutex::new((0, 0.0)))
    }

    pub fn note(
        stream: *mut c_void,
        weight: super::w4_pipe::Weight,
        decode: &dyn Fn(super::w4_pipe::Weight, usize, *mut c_void) -> apxinf_core::Result<()>,
    ) {
        {
            let mut totals = totals().lock().unwrap();
            totals.0 += 1;
            totals.1 += (weight.n * weight.k * 2) as f64;
            if totals.0 % 142 == 0 {
                eprintln!(
                    "w4_dec_total calls={} decoded={:.2} GB",
                    totals.0,
                    totals.1 / 1e9
                );
            }
        }
        {
            let mut seen = seen().lock().unwrap();
            let key = Key { n: weight.n, k: weight.k };
            if seen.contains(&key) {
                return;
            }
            seen.push(key);
        }
        let _ = decode(weight, 0, stream);
        unsafe { musaDeviceSynchronize() };
        let iterations = 10;
        let start = Instant::now();
        for _ in 0..iterations {
            let _ = decode(weight, 0, stream);
        }
        unsafe { musaDeviceSynchronize() };
        let ms = start.elapsed().as_secs_f64() * 1000.0 / iterations as f64;
        let bytes = (weight.n * weight.k / 2 + weight.n * (weight.k / 16) * 2 + weight.n * weight.k * 2) as f64;
        eprintln!(
            "w4_dec n={} k={} ms={:.4} GBps={:.1}",
            weight.n,
            weight.k,
            ms,
            bytes / ms / 1e6
        );
    }
}
