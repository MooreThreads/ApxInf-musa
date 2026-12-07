//! Fixed-shape OpenWAM 30-layer hybrid inference core.
//! The apxinf-openwam-c adapter exchanges device pointers and final hidden states.
//! See scripts/openwam and doc/openwam-hybrid.md for resources and validation.
//! File-based diagnostic helpers share the same implementation.
//!
//! Modulation is reconstructed from the per-step `time_mod` plus the resident
//! static per-layer parameter. The scale chunks use `1 + (t + mod)` with two
//! roundings, matching the reference path that was validated against PyTorch.

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use apxinf_core::{DType, Shape, Tensor};
use apxinf_musa::{
    MusaBuffer, MusaContext,
    kernels::{
        attention::{noncausal, noncausal_masked, noncausal_masked_prepared, PrefixVisibility},
        elementwise::{
            add, bias_bf16, concat_rows_bf16, gather_rows_bf16_prepared, gelu_bf16, mul,
            prepare_row_indices,
        },
        gemm::gemm_bf16_bias,
        norm::{layer_bf16, rms_bf16_openwam},
        rope::apply_precomputed_interleaved_bf16,
    },
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const VTOK: usize = 1080;
pub const ATOK: usize = 32;
pub const TOTAL: usize = VTOK + ATOK;
pub const VDIM: usize = 3072;
pub const ADIM: usize = 1024;
pub const ATTN: usize = 3072;
pub const VFFN: usize = 14336;
pub const AFFN: usize = 4096;
pub const CTX: usize = 513;
pub const HEADS: usize = 24;
pub const HEAD_DIM: usize = 128;

/// Env-gated per-category timing for the 30-layer body.
///
/// Every boundary synchronizes, so a profiled step is slower than the real one;
/// the category shares are what this exists to report. Off unless
/// `APXINF_OPENWAM_PROFILE_OPS` is present and not `0`.
struct OpProf {
    acc: std::collections::BTreeMap<&'static str, f64>,
    cur: Option<&'static str>,
    t: Instant,
    on: bool,
}

impl OpProf {
    fn new(on: bool) -> Self {
        Self { acc: std::collections::BTreeMap::new(), cur: None, t: Instant::now(), on }
    }

    fn mark(&mut self, ctx: &MusaContext, name: &'static str) -> Result<()> {
        if !self.on {
            return Ok(());
        }
        if let Some(cur) = self.cur {
            ctx.synchronize()?;
            *self.acc.entry(cur).or_insert(0.0) += self.t.elapsed().as_secs_f64();
        }
        self.cur = Some(name);
        self.t = Instant::now();
        Ok(())
    }

    fn finish(&mut self, ctx: &MusaContext) -> Result<()> {
        if !self.on {
            return Ok(());
        }
        if let Some(cur) = self.cur.take() {
            ctx.synchronize()?;
            *self.acc.entry(cur).or_insert(0.0) += self.t.elapsed().as_secs_f64();
        }
        let total: f64 = self.acc.values().sum();
        let mut line = String::from("OPENWAM_PROFILE_OPS");
        for (k, v) in &self.acc {
            line.push_str(&format!(" {k}={v:.6}"));
        }
        line.push_str(&format!(" total={total:.6}"));
        eprintln!("{line}");
        Ok(())
    }
}

/// Per-step timings returned by [`OpenWamChain::step_files`].
pub struct StepTimings {
    pub read_input_s: f64,
    pub total_s: f64,
    pub mod_prepare_s: f64,
    pub layers_s: f64,
    pub save_s: f64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub layer_s: Vec<f64>,
    pub mod_s: Vec<f64>,
}

/// The twelve modulation matrices consumed by one layer.
struct Mod12 {
    v_shift: Tensor,
    v_scale: Tensor,
    v_gate: Tensor,
    v_shift_mlp: Tensor,
    v_scale_mlp: Tensor,
    v_gate_mlp: Tensor,
    a_shift: Tensor,
    a_scale: Tensor,
    a_gate: Tensor,
    a_shift_mlp: Tensor,
    a_scale_mlp: Tensor,
    a_gate_mlp: Tensor,
}

fn upload_host(ctx: &MusaContext, bytes: &[u8], dims: &[usize]) -> Result<Tensor> {
    let expected = dims.iter().product::<usize>() * 2;
    if bytes.len() != expected {
        return Err(format!(
            "invalid size: got {}, expected {} for {:?}",
            bytes.len(), expected, dims
        ).into());
    }
    let buffer = MusaBuffer::alloc_on(ctx, bytes.len())?;
    buffer.copy_from_host(bytes)?;
    Ok(buffer.as_tensor(Shape::new(dims.to_vec()), DType::BF16)?)
}

fn upload_i8(ctx: &MusaContext, bytes: &[u8], dims: &[usize]) -> Result<Tensor> {
    let expected = dims.iter().product::<usize>();
    if bytes.len() != expected {
        return Err(format!(
            "invalid mask size: got {}, expected {} for {:?}",
            bytes.len(), expected, dims
        ).into());
    }
    let buffer = MusaBuffer::alloc_on(ctx, bytes.len())?;
    buffer.copy_from_host(bytes)?;
    Ok(buffer.as_tensor(Shape::new(dims.to_vec()), DType::I8)?)
}

fn bf(ctx: &MusaContext, dir: &Path, name: &str, dims: &[usize]) -> Result<Tensor> {
    upload_host(ctx, &std::fs::read(dir.join(name))?, dims)
}

fn split_modulation(ctx: &MusaContext, path: &Path, cols: usize) -> Result<Vec<Tensor>> {
    let bytes = std::fs::read(path)?;
    let row = cols * 2;
    if bytes.len() != 6 * row {
        return Err(format!(
            "modulation {path:?} has {} bytes, expected {} for 6x{cols} BF16",
            bytes.len(), 6 * row
        ).into());
    }
    let mut parts = Vec::with_capacity(6);
    for j in 0..6 {
        parts.push(upload_host(ctx, &bytes[j * row..(j + 1) * row], &[cols])?);
    }
    Ok(parts)
}

struct VideoW {
    q_w: Tensor, q_b: Tensor, k_w: Tensor, k_b: Tensor, v_w: Tensor, v_b: Tensor,
    o_w: Tensor, o_b: Tensor, nq: Tensor, nk: Tensor,
    cq_w: Tensor, cq_b: Tensor, ck_w: Tensor, ck_b: Tensor,
    cv_w: Tensor, cv_b: Tensor, co_w: Tensor, co_b: Tensor,
    cnq: Tensor, cnk: Tensor, n3w: Tensor, n3b: Tensor,
    f0w: Tensor, f0b: Tensor, f2w: Tensor, f2b: Tensor,
    mods: Vec<Tensor>,
}

struct ActionW {
    q_w: Tensor, q_b: Tensor, k_w: Tensor, k_b: Tensor, v_w: Tensor, v_b: Tensor,
    o_w: Tensor, o_b: Tensor, nq: Tensor, nk: Tensor,
    lnw: Tensor, lnb: Tensor,
    cq_w: Tensor, cq_b: Tensor, ck_w: Tensor, ck_b: Tensor,
    cv_w: Tensor, cv_b: Tensor, co_w: Tensor, co_b: Tensor,
    cnq: Tensor, cnk: Tensor, f0w: Tensor, f0b: Tensor, f2w: Tensor, f2b: Tensor,
    mods: Vec<Tensor>,
}

struct LayerW { v: VideoW, a: ActionW }

struct Shared {
    joint_plan: Option<PrefixVisibility>,
    joint_mask: Tensor, v_ctx_mask: Tensor, a_ctx_mask: Tensor,
    v_cos: MusaBuffer, v_sin: MusaBuffer, a_cos: MusaBuffer,
    a_sin: MusaBuffer, v_ones: Tensor, v_zeros: Tensor, a_ones: Tensor, a_zeros: Tensor,
    video_idx: apxinf_musa::kernels::elementwise::PreparedRowIndices,
    action_idx: apxinf_musa::kernels::elementwise::PreparedRowIndices,
    /// Context rows selected by the broadcast mask, and how many there are.
    /// With the full 513-column padding this is every row; for this sample it
    /// is 21 (0..19 and 512), and the per-layer K/V projections and
    /// cross-attention then compute only those rows.
    v_ctx_s: Tensor, a_ctx_s: Tensor, v_ctx_valid: usize, a_ctx_valid: usize,
}

/// Indices of the valid rows of a broadcast context mask.
///
/// The mask is `[tokens, CTX]` and must be identical on every row. The valid
/// set need not be a prefix (this sample keeps 0..19 and 512); rows are
/// gathered explicitly, so order is preserved. Returns `None` when the mask is
/// unusable or selects every column, in which case the full context is kept.
fn mask_row_indices(mask: &[u8], rows: usize, cols: usize) -> Option<Vec<usize>> {
    if rows == 0 || cols == 0 || mask.len() != rows * cols {
        return None;
    }
    let first = &mask[..cols];
    if !mask.chunks_exact(cols).all(|row| row == first) {
        return None;
    }
    let idx: Vec<usize> = first
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v != 0 { Some(i) } else { None })
        .collect();
    if idx.is_empty() || idx.len() == cols {
        None
    } else {
        Some(idx)
    }
}

fn gather_rows(bytes: &[u8], cols: usize, idx: &[usize]) -> Vec<u8> {
    let row = cols * 2; // BF16
    let mut out = Vec::with_capacity(idx.len() * row);
    for &i in idx {
        out.extend_from_slice(&bytes[i * row..(i + 1) * row]);
    }
    out
}

fn load_shared(ctx: &MusaContext, root: &Path) -> Result<Shared> {
    let s = root.join("shared");
    let v_cos = {
        let b = std::fs::read(s.join("v_rope_cos.bin"))?;
        let m = MusaBuffer::alloc_on(ctx, b.len())?;
        m.copy_from_host(&b)?;
        m
    };
    let v_sin = {
        let b = std::fs::read(s.join("v_rope_sin.bin"))?;
        let m = MusaBuffer::alloc_on(ctx, b.len())?;
        m.copy_from_host(&b)?;
        m
    };
    let a_cos = {
        let b = std::fs::read(s.join("a_cos.bin"))?;
        let m = MusaBuffer::alloc_on(ctx, b.len())?;
        m.copy_from_host(&b)?;
        m
    };
    let a_sin = {
        let b = std::fs::read(s.join("a_sin.bin"))?;
        let m = MusaBuffer::alloc_on(ctx, b.len())?;
        m.copy_from_host(&b)?;
        m
    };
    let video_idx = prepare_row_indices(ctx, &(0..VTOK).collect::<Vec<_>>(), TOTAL)?;
    let action_idx = prepare_row_indices(ctx, &(VTOK..TOTAL).collect::<Vec<_>>(), TOTAL)?;
    // The context is padded to CTX columns; the broadcast mask marks the valid
    // rows (this sample: 21 of 513). Gather those rows once so the per-layer
    // K/V projections and cross-attention never compute masked padding.
    // APXINF_OPENWAM_CTX_SLICE=0 keeps the full-width path for comparison.
    let v_ctx_bytes = std::fs::read(s.join("v_context.bin"))?;
    let a_ctx_bytes = std::fs::read(s.join("a_context.bin"))?;
    let v_mask_bytes = std::fs::read(s.join("v_context_mask.bin"))?;
    let a_mask_bytes = std::fs::read(s.join("a_context_mask.bin"))?;
    if v_ctx_bytes.len() != CTX * VDIM * 2 || a_ctx_bytes.len() != CTX * ADIM * 2 {
        return Err("context file size does not match [CTX, dim] BF16".into());
    }
    let slice_ctx = !matches!(std::env::var("APXINF_OPENWAM_CTX_SLICE"), Ok(v) if v == "0");
    let v_rows = if slice_ctx { mask_row_indices(&v_mask_bytes, VTOK, CTX) } else { None };
    let a_rows = if slice_ctx { mask_row_indices(&a_mask_bytes, ATOK, CTX) } else { None };
    let v_ctx_valid = v_rows.as_ref().map_or(CTX, |r| r.len());
    let a_ctx_valid = a_rows.as_ref().map_or(CTX, |r| r.len());
    let v_ctx_s = match &v_rows {
        Some(idx) => upload_host(ctx, &gather_rows(&v_ctx_bytes, VDIM, idx), &[idx.len(), VDIM])?,
        None => upload_host(ctx, &v_ctx_bytes, &[CTX, VDIM])?,
    };
    let a_ctx_s = match &a_rows {
        Some(idx) => upload_host(ctx, &gather_rows(&a_ctx_bytes, ADIM, idx), &[idx.len(), ADIM])?,
        None => upload_host(ctx, &a_ctx_bytes, &[CTX, ADIM])?,
    };
    eprintln!(
        "OPENWAM_CTX_SLICE v_valid={v_ctx_valid}/{CTX} a_valid={a_ctx_valid}/{CTX} enabled={slice_ctx}"
    );
    let joint_bytes = std::fs::read(s.join("joint_mask.bin"))?;
    let joint_plan = PrefixVisibility::from_mask(&joint_bytes, TOTAL);
    eprintln!("OPENWAM_JOINT_PLAN {:?}", joint_plan);
    Ok(Shared {
        joint_plan,
        joint_mask: upload_i8(ctx, &std::fs::read(s.join("joint_mask.bin"))?, &[TOTAL, TOTAL])?,
        v_ctx_mask: upload_i8(ctx, &v_mask_bytes, &[VTOK, CTX])?,
        a_ctx_mask: upload_i8(ctx, &a_mask_bytes, &[ATOK, CTX])?,
        v_ctx_s, a_ctx_s, v_ctx_valid, a_ctx_valid,
        v_cos, v_sin, a_cos, a_sin,
        v_ones: bf(ctx, &s, "v_ones.bin", &[VDIM])?,
        v_zeros: bf(ctx, &s, "v_zeros.bin", &[VDIM])?,
        a_ones: bf(ctx, &s, "a_ones.bin", &[ADIM])?,
        a_zeros: bf(ctx, &s, "a_zeros.bin", &[ADIM])?,
        video_idx, action_idx,
    })
}

fn load_layer(ctx: &MusaContext, d: &Path) -> Result<LayerW> {
    let w = d.join("weights");
    let v = VideoW {
        q_w: bf(ctx, &w, "v_self_attn_q_weight.bin", &[VDIM, ATTN])?,
        q_b: bf(ctx, &w, "v_self_attn_q_bias.bin", &[ATTN])?,
        k_w: bf(ctx, &w, "v_self_attn_k_weight.bin", &[VDIM, ATTN])?,
        k_b: bf(ctx, &w, "v_self_attn_k_bias.bin", &[ATTN])?,
        v_w: bf(ctx, &w, "v_self_attn_v_weight.bin", &[VDIM, ATTN])?,
        v_b: bf(ctx, &w, "v_self_attn_v_bias.bin", &[ATTN])?,
        o_w: bf(ctx, &w, "v_self_attn_o_weight.bin", &[ATTN, VDIM])?,
        o_b: bf(ctx, &w, "v_self_attn_o_bias.bin", &[VDIM])?,
        nq: bf(ctx, &w, "v_self_attn_norm_q_weight.bin", &[ATTN])?,
        nk: bf(ctx, &w, "v_self_attn_norm_k_weight.bin", &[ATTN])?,
        cq_w: bf(ctx, &w, "v_cross_attn_q_weight.bin", &[VDIM, VDIM])?,
        cq_b: bf(ctx, &w, "v_cross_attn_q_bias.bin", &[VDIM])?,
        ck_w: bf(ctx, &w, "v_cross_attn_k_weight.bin", &[VDIM, VDIM])?,
        ck_b: bf(ctx, &w, "v_cross_attn_k_bias.bin", &[VDIM])?,
        cv_w: bf(ctx, &w, "v_cross_attn_v_weight.bin", &[VDIM, VDIM])?,
        cv_b: bf(ctx, &w, "v_cross_attn_v_bias.bin", &[VDIM])?,
        co_w: bf(ctx, &w, "v_cross_attn_o_weight.bin", &[ATTN, VDIM])?,
        co_b: bf(ctx, &w, "v_cross_attn_o_bias.bin", &[VDIM])?,
        cnq: bf(ctx, &w, "v_cross_attn_norm_q_weight.bin", &[VDIM])?,
        cnk: bf(ctx, &w, "v_cross_attn_norm_k_weight.bin", &[VDIM])?,
        n3w: bf(ctx, &w, "v_norm3_weight.bin", &[VDIM])?,
        n3b: bf(ctx, &w, "v_norm3_bias.bin", &[VDIM])?,
        f0w: bf(ctx, &w, "v_ffn_0_weight.bin", &[VDIM, VFFN])?,
        f0b: bf(ctx, &w, "v_ffn_0_bias.bin", &[VFFN])?,
        f2w: bf(ctx, &w, "v_ffn_2_weight.bin", &[VFFN, VDIM])?,
        f2b: bf(ctx, &w, "v_ffn_2_bias.bin", &[VDIM])?,
        mods: split_modulation(ctx, &w.join("v_modulation.bin"), VDIM)?,
    };
    let a = ActionW {
        q_w: bf(ctx, &w, "a_self_attn_q_weight.bin", &[ADIM, ATTN])?,
        q_b: bf(ctx, &w, "a_self_attn_q_bias.bin", &[ATTN])?,
        k_w: bf(ctx, &w, "a_self_attn_k_weight.bin", &[ADIM, ATTN])?,
        k_b: bf(ctx, &w, "a_self_attn_k_bias.bin", &[ATTN])?,
        v_w: bf(ctx, &w, "a_self_attn_v_weight.bin", &[ADIM, ATTN])?,
        v_b: bf(ctx, &w, "a_self_attn_v_bias.bin", &[ATTN])?,
        o_w: bf(ctx, &w, "a_self_attn_o_weight.bin", &[ATTN, ADIM])?,
        o_b: bf(ctx, &w, "a_self_attn_o_bias.bin", &[ADIM])?,
        nq: bf(ctx, &w, "a_self_attn_norm_q_weight.bin", &[ATTN])?,
        nk: bf(ctx, &w, "a_self_attn_norm_k_weight.bin", &[ATTN])?,
        lnw: bf(ctx, &w, "a_context_attn_norm_weight.bin", &[ADIM])?,
        lnb: bf(ctx, &w, "a_context_attn_norm_bias.bin", &[ADIM])?,
        cq_w: bf(ctx, &w, "a_cross_attn_q_weight.bin", &[ADIM, ATTN])?,
        cq_b: bf(ctx, &w, "a_cross_attn_q_bias.bin", &[ATTN])?,
        ck_w: bf(ctx, &w, "a_cross_attn_k_weight.bin", &[ADIM, ATTN])?,
        ck_b: bf(ctx, &w, "a_cross_attn_k_bias.bin", &[ATTN])?,
        cv_w: bf(ctx, &w, "a_cross_attn_v_weight.bin", &[ADIM, ATTN])?,
        cv_b: bf(ctx, &w, "a_cross_attn_v_bias.bin", &[ATTN])?,
        co_w: bf(ctx, &w, "a_cross_attn_o_weight.bin", &[ATTN, ADIM])?,
        co_b: bf(ctx, &w, "a_cross_attn_o_bias.bin", &[ADIM])?,
        cnq: bf(ctx, &w, "a_cross_attn_norm_q_weight.bin", &[ATTN])?,
        cnk: bf(ctx, &w, "a_cross_attn_norm_k_weight.bin", &[ATTN])?,
        f0w: bf(ctx, &w, "a_ffn_0_weight.bin", &[ADIM, AFFN])?,
        f0b: bf(ctx, &w, "a_ffn_0_bias.bin", &[AFFN])?,
        f2w: bf(ctx, &w, "a_ffn_2_weight.bin", &[AFFN, ADIM])?,
        f2b: bf(ctx, &w, "a_ffn_2_bias.bin", &[ADIM])?,
        mods: split_modulation(ctx, &w.join("a_modulation.bin"), ADIM)?,
    };
    Ok(LayerW { v, a })
}

fn gemm(ctx: &MusaContext, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(gemm_bf16_bias(ctx, x, w, b)?)
}

fn tree_bytes(root: &Path) -> u64 {
    let mut total = 0u64;
    let mut add_dir = |dir: std::path::PathBuf| {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                if let Ok(m) = e.metadata() {
                    if m.is_file() {
                        total += m.len();
                    }
                }
            }
        }
    };
    add_dir(root.join("shared"));
    for i in 0..30 {
        add_dir(root.join(format!("layer_{i:02}")).join("weights"));
    }
    total
}

struct StepGraph {
    graph: apxinf_musa::CapturedGraph,
    inputs: Vec<Tensor>,
    outputs: (Tensor, Tensor),
    // Keep the arena alive for buffer addresses retained by the captured graph.
    _session: apxinf_musa::ExecutionSession,
    replays: usize,
}

pub struct OpenWamChain {
    graph_state: std::cell::RefCell<Option<StepGraph>>,
    sh: Shared,
    layers: Vec<LayerW>,
    weight_bytes: u64,
    profile_ops: bool,
    // Rust drops fields in declaration order. Release graph/tensors first so
    // their cached allocations are drained when the context destroys its stream.
    ctx: std::sync::Arc<MusaContext>,
}

impl OpenWamChain {
    pub fn load(root: &Path, device: usize) -> Result<Self> {
        let ctx = std::sync::Arc::new(MusaContext::new(device)?);
        let sh = load_shared(&ctx, root)?;
        let mut layers = Vec::with_capacity(30);
        for i in 0..30 {
            layers.push(load_layer(&ctx, &root.join(format!("layer_{i:02}")))?);
        }
        let weight_bytes = tree_bytes(root);
        let profile_ops = matches!(std::env::var("APXINF_OPENWAM_PROFILE_OPS"), Ok(v) if v != "0");
        Ok(Self { ctx, graph_state: std::cell::RefCell::new(None), sh, layers, weight_bytes, profile_ops })
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Upload one BF16 device tensor from a caller-owned pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must point to at least `dims.product() * 2` bytes of valid device
    /// memory on this chain's device. The caller must keep that memory alive
    /// until the copy returns (it is synchronous) and must have synchronised
    /// whatever stream produced it.
    #[allow(unused_unsafe)]
    pub unsafe fn upload_device(&self, ptr: *const c_void, dims: &[usize]) -> Result<Tensor> {
        if ptr.is_null() {
            return Err("null device input pointer".into());
        }
        let bytes = dims.iter().product::<usize>() * 2;
        let buffer = MusaBuffer::alloc_on(&self.ctx, bytes)?;
        unsafe { buffer.copy_from_device_ptr(ptr)? };
        Ok(buffer.as_tensor(Shape::new(dims.to_vec()), DType::BF16)?)
    }

    /// Copy a resident tensor into a caller-owned device pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must point to at least `tensor`'s byte size of valid device memory
    /// on this chain's device; it must not alias the source tensor. The copy is
    /// synchronous after the internal stream synchronisation.
    #[allow(unused_unsafe)]
    pub unsafe fn copy_tensor_to_device_ptr(&self, t: &Tensor, ptr: *mut c_void) -> Result<()> {
        if ptr.is_null() {
            return Err("null device output pointer".into());
        }
        let b = MusaBuffer::from_tensor(t)?;
        unsafe { b.copy_to_device_ptr(ptr)? };
        Ok(())
    }

    /// The shared 30-layer body. `mods` supplies the twelve modulation
    /// matrices for layer `i`; the worker reads them from files, the C ABI
    /// rebuilds them from resident parameters and time_mod.
    fn run_layers<F>(
        &self,
        x_v: &mut Tensor,
        x_a: &mut Tensor,
        profile: bool,
        prof: &mut OpProf,
        mut mods: F,
    ) -> Result<Vec<f64>>
    where
        F: FnMut(&LayerW, usize) -> Result<Mod12>,
    {
        let ctx = &self.ctx;
        let sh = &self.sh;
        let mut walls = Vec::with_capacity(30);
        for i in 0..30usize {
            let t_layer = Instant::now();
            let lw = &self.layers[i];
            prof.mark(ctx, "mod")?;
            let m = mods(lw, i)?;

            prof.mark(ctx, "v_norm")?;
            let v_normed = layer_bf16(ctx, x_v, &sh.v_ones, &sh.v_zeros, 1e-6)?;
            let vh = add(ctx, &mul(ctx, &v_normed, &m.v_scale)?, &m.v_shift)?;
            prof.mark(ctx, "v_qkv")?;
            let vq_lin = gemm(ctx, &vh, &lw.v.q_w, &lw.v.q_b)?;
            let vk_lin = gemm(ctx, &vh, &lw.v.k_w, &lw.v.k_b)?;
            let vv = gemm(ctx, &vh, &lw.v.v_w, &lw.v.v_b)?;
            prof.mark(ctx, "v_qk_rope")?;
            let vq0 = rms_bf16_openwam(ctx, &vq_lin, &lw.v.nq, 1e-6)?;
            let vk0 = rms_bf16_openwam(ctx, &vk_lin, &lw.v.nk, 1e-6)?;
            let vq3 = vq0.reshape(Shape::new(vec![VTOK, HEADS, HEAD_DIM]))?;
            let vk3 = vk0.reshape(Shape::new(vec![VTOK, HEADS, HEAD_DIM]))?;
            let vq = apply_precomputed_interleaved_bf16(ctx, &vq3, &sh.v_cos, &sh.v_sin, HEADS, HEAD_DIM)?
                .reshape(Shape::new(vec![VTOK, VDIM]))?;
            let vk = apply_precomputed_interleaved_bf16(ctx, &vk3, &sh.v_cos, &sh.v_sin, HEADS, HEAD_DIM)?
                .reshape(Shape::new(vec![VTOK, VDIM]))?;

            prof.mark(ctx, "a_norm_qkv")?;
            let a_normed = layer_bf16(ctx, x_a, &sh.a_ones, &sh.a_zeros, 1e-6)?;
            let ah = add(ctx, &mul(ctx, &a_normed, &m.a_scale)?, &m.a_shift)?;
            let aq_lin = gemm(ctx, &ah, &lw.a.q_w, &lw.a.q_b)?;
            let ak_lin = gemm(ctx, &ah, &lw.a.k_w, &lw.a.k_b)?;
            let av = gemm(ctx, &ah, &lw.a.v_w, &lw.a.v_b)?;
            prof.mark(ctx, "a_qk_rope")?;
            let aq0 = rms_bf16_openwam(ctx, &aq_lin, &lw.a.nq, 1e-6)?;
            let ak0 = rms_bf16_openwam(ctx, &ak_lin, &lw.a.nk, 1e-6)?;
            let aq3 = aq0.reshape(Shape::new(vec![ATOK, HEADS, HEAD_DIM]))?;
            let ak3 = ak0.reshape(Shape::new(vec![ATOK, HEADS, HEAD_DIM]))?;
            let aq = apply_precomputed_interleaved_bf16(ctx, &aq3, &sh.a_cos, &sh.a_sin, HEADS, HEAD_DIM)?
                .reshape(Shape::new(vec![ATOK, ATTN]))?;
            let ak = apply_precomputed_interleaved_bf16(ctx, &ak3, &sh.a_cos, &sh.a_sin, HEADS, HEAD_DIM)?
                .reshape(Shape::new(vec![ATOK, ATTN]))?;

            prof.mark(ctx, "concat")?;
            let q_all = concat_rows_bf16(ctx, &vq, &aq)?;
            let k_all = concat_rows_bf16(ctx, &vk, &ak)?;
            let v_all = concat_rows_bf16(ctx, &vv, &av)?;
            let q3 = q_all.reshape(Shape::new(vec![TOTAL, HEADS, HEAD_DIM]))?;
            let k3 = k_all.reshape(Shape::new(vec![TOTAL, HEADS, HEAD_DIM]))?;
            let v3 = v_all.reshape(Shape::new(vec![TOTAL, HEADS, HEAD_DIM]))?;
            prof.mark(ctx, "self_attn")?;
            let mixed = noncausal_masked_prepared(ctx, &q3, &k3, &v3, &sh.joint_mask, HEADS, HEAD_DIM, sh.joint_plan.as_ref())?;
            prof.mark(ctx, "gather")?;
            let attn_v = gather_rows_bf16_prepared(ctx, &mixed, &sh.video_idx)?;
            let attn_a = gather_rows_bf16_prepared(ctx, &mixed, &sh.action_idx)?;

            prof.mark(ctx, "v_o")?;
            let vo = gemm(ctx, &attn_v, &lw.v.o_w, &lw.v.o_b)?;
            let v_x1 = add(ctx, x_v, &mul(ctx, &m.v_gate, &vo)?)?;
            prof.mark(ctx, "v_cross")?;
            let v_ctx_norm = layer_bf16(ctx, &v_x1, &lw.v.n3w, &lw.v.n3b, 1e-6)?;
            let vcq = gemm(ctx, &v_ctx_norm, &lw.v.cq_w, &lw.v.cq_b)?;
            let vck = gemm(ctx, &sh.v_ctx_s, &lw.v.ck_w, &lw.v.ck_b)?;
            let vcv = gemm(ctx, &sh.v_ctx_s, &lw.v.cv_w, &lw.v.cv_b)?;
            let vcqn = rms_bf16_openwam(ctx, &vcq, &lw.v.cnq, 1e-6)?;
            let vckn = rms_bf16_openwam(ctx, &vck, &lw.v.cnk, 1e-6)?;
            let vcq3 = vcqn.reshape(Shape::new(vec![VTOK, HEADS, HEAD_DIM]))?;
            let vck3 = vckn.reshape(Shape::new(vec![sh.v_ctx_valid, HEADS, HEAD_DIM]))?;
            let vcv3 = vcv.reshape(Shape::new(vec![sh.v_ctx_valid, HEADS, HEAD_DIM]))?;
            let v_attn = if sh.v_ctx_valid == CTX {
                noncausal_masked(ctx, &vcq3, &vck3, &vcv3, &sh.v_ctx_mask, HEADS, HEAD_DIM)?
            } else {
                noncausal(ctx, &vcq3, &vck3, &vcv3, HEADS, HEAD_DIM)?
            };
            let v_cross = gemm(ctx, &v_attn, &lw.v.co_w, &lw.v.co_b)?;
            let v_x2 = add(ctx, &v_x1, &v_cross)?;
            prof.mark(ctx, "v_mlp")?;
            let v_normed2 = layer_bf16(ctx, &v_x2, &sh.v_ones, &sh.v_zeros, 1e-6)?;
            let v_mlp = add(ctx, &mul(ctx, &v_normed2, &m.v_scale_mlp)?, &m.v_shift_mlp)?;
            let v_hidden = gemm(ctx, &v_mlp, &lw.v.f0w, &lw.v.f0b)?;
            let v_act = gelu_bf16(ctx, &v_hidden)?;
            let v_ffn = gemm(ctx, &v_act, &lw.v.f2w, &lw.v.f2b)?;
            let v_next = add(ctx, &v_x2, &mul(ctx, &m.v_gate_mlp, &v_ffn)?)?;

            prof.mark(ctx, "a_out")?;
            let ao = gemm(ctx, &attn_a, &lw.a.o_w, &lw.a.o_b)?;
            let a_x1 = add(ctx, x_a, &mul(ctx, &m.a_gate, &ao)?)?;
            let a_ctx_norm = layer_bf16(ctx, &a_x1, &lw.a.lnw, &lw.a.lnb, 1e-6)?;
            let acq = gemm(ctx, &a_ctx_norm, &lw.a.cq_w, &lw.a.cq_b)?;
            let ack = gemm(ctx, &sh.a_ctx_s, &lw.a.ck_w, &lw.a.ck_b)?;
            let acv = gemm(ctx, &sh.a_ctx_s, &lw.a.cv_w, &lw.a.cv_b)?;
            let acqn = rms_bf16_openwam(ctx, &acq, &lw.a.cnq, 1e-6)?;
            let ackn = rms_bf16_openwam(ctx, &ack, &lw.a.cnk, 1e-6)?;
            let acq3 = acqn.reshape(Shape::new(vec![ATOK, HEADS, HEAD_DIM]))?;
            let ack3 = ackn.reshape(Shape::new(vec![sh.a_ctx_valid, HEADS, HEAD_DIM]))?;
            let acv3 = acv.reshape(Shape::new(vec![sh.a_ctx_valid, HEADS, HEAD_DIM]))?;
            let a_attn = if sh.a_ctx_valid == CTX {
                noncausal_masked(ctx, &acq3, &ack3, &acv3, &sh.a_ctx_mask, HEADS, HEAD_DIM)?
            } else {
                noncausal(ctx, &acq3, &ack3, &acv3, HEADS, HEAD_DIM)?
            };
            let a_cross = gemm(ctx, &a_attn, &lw.a.co_w, &lw.a.co_b)?;
            let a_x2 = add(ctx, &a_x1, &a_cross)?;
            let a_normed2 = layer_bf16(ctx, &a_x2, &sh.a_ones, &sh.a_zeros, 1e-6)?;
            let a_mlp = add(ctx, &mul(ctx, &a_normed2, &m.a_scale_mlp)?, &m.a_shift_mlp)?;
            let a_hidden = gemm(ctx, &a_mlp, &lw.a.f0w, &lw.a.f0b)?;
            let a_act = gelu_bf16(ctx, &a_hidden)?;
            let a_ffn = gemm(ctx, &a_act, &lw.a.f2w, &lw.a.f2b)?;
            let a_next = add(ctx, &a_x2, &mul(ctx, &m.a_gate_mlp, &a_ffn)?)?;

            *x_v = v_next;
            *x_a = a_next;
            if profile {
                ctx.synchronize()?;
            }
            walls.push(t_layer.elapsed().as_secs_f64());
        }
        Ok(walls)
    }

    /// File-based step used by the resident worker. `broadcast` selects the
    /// H4.1 protocol (six per-step time_mod files) instead of the expanded
    /// per-layer files.
    pub fn step_files(&self, dir: &Path, broadcast: bool, profile: bool) -> Result<StepTimings> {
        let t_step = Instant::now();
        let mut x_v = bf(&self.ctx, dir, "v_x.bin", &[VTOK, VDIM])?;
        let mut x_a = bf(&self.ctx, dir, "a_x.bin", &[ATOK, ADIM])?;
        let read_input_s = t_step.elapsed().as_secs_f64();
        let mut bytes_read = ((VTOK * VDIM + ATOK * ADIM) * 2) as u64;
        let mut pre_mod_s = 0.0f64;
        let mut vm = Vec::new();
        let mut am = Vec::new();
        if broadcast {
            let t_upload = Instant::now();
            for j in 0..6 {
                vm.push(bf(&self.ctx, dir, &format!("v_t_mod_{j}.bin"), &[VTOK, VDIM])?);
            }
            for j in 0..6 {
                am.push(bf(&self.ctx, dir, &format!("a_t_mod_{j}.bin"), &[ATOK, ADIM])?);
            }
            pre_mod_s = t_upload.elapsed().as_secs_f64();
            bytes_read += (6 * (VTOK * VDIM + ATOK * ADIM) * 2) as u64;
        }
        let mut layer_mod_s = Vec::with_capacity(30);
        let mut prof = OpProf::new(false);
        let walls = {
            let ctx = &self.ctx;
            let sh = &self.sh;
            self.run_layers(&mut x_v, &mut x_a, profile, &mut prof, |lw, i| {
                let t_mod = Instant::now();
                let m = if broadcast {
                    let mv = &lw.v.mods;
                    let ma = &lw.a.mods;
                    let mut v_scale_sum = bias_bf16(ctx, &vm[1], Some(&mv[1]))?;
                    let mut a_scale_sum = bias_bf16(ctx, &am[1], Some(&ma[1]))?;
                    let v_scale = bias_bf16(ctx, &v_scale_sum, Some(&sh.v_ones))?;
                    let a_scale = bias_bf16(ctx, &a_scale_sum, Some(&sh.a_ones))?;
                    v_scale_sum = bias_bf16(ctx, &vm[4], Some(&mv[4]))?;
                    a_scale_sum = bias_bf16(ctx, &am[4], Some(&ma[4]))?;
                    let v_scale_mlp = bias_bf16(ctx, &v_scale_sum, Some(&sh.v_ones))?;
                    let a_scale_mlp = bias_bf16(ctx, &a_scale_sum, Some(&sh.a_ones))?;
                    Mod12 {
                        v_shift: bias_bf16(ctx, &vm[0], Some(&mv[0]))?,
                        v_scale,
                        v_gate: bias_bf16(ctx, &vm[2], Some(&mv[2]))?,
                        v_shift_mlp: bias_bf16(ctx, &vm[3], Some(&mv[3]))?,
                        v_scale_mlp,
                        v_gate_mlp: bias_bf16(ctx, &vm[5], Some(&mv[5]))?,
                        a_shift: bias_bf16(ctx, &am[0], Some(&ma[0]))?,
                        a_scale,
                        a_gate: bias_bf16(ctx, &am[2], Some(&ma[2]))?,
                        a_shift_mlp: bias_bf16(ctx, &am[3], Some(&ma[3]))?,
                        a_scale_mlp,
                        a_gate_mlp: bias_bf16(ctx, &am[5], Some(&ma[5]))?,
                    }
                } else {
                    let d = dir.join(format!("layer_{i:02}"));
                    Mod12 {
                        v_shift: bf(ctx, &d, "v_shift_msa.bin", &[VTOK, VDIM])?,
                        v_scale: bf(ctx, &d, "v_scale_msa.bin", &[VTOK, VDIM])?,
                        v_gate: bf(ctx, &d, "v_gate_msa.bin", &[VTOK, VDIM])?,
                        v_shift_mlp: bf(ctx, &d, "v_shift_mlp.bin", &[VTOK, VDIM])?,
                        v_scale_mlp: bf(ctx, &d, "v_scale_mlp.bin", &[VTOK, VDIM])?,
                        v_gate_mlp: bf(ctx, &d, "v_gate_mlp.bin", &[VTOK, VDIM])?,
                        a_shift: bf(ctx, &d, "a_shift_msa.bin", &[ATOK, ADIM])?,
                        a_scale: bf(ctx, &d, "a_scale_msa.bin", &[ATOK, ADIM])?,
                        a_gate: bf(ctx, &d, "a_gate_msa.bin", &[ATOK, ADIM])?,
                        a_shift_mlp: bf(ctx, &d, "a_shift_mlp.bin", &[ATOK, ADIM])?,
                        a_scale_mlp: bf(ctx, &d, "a_scale_mlp.bin", &[ATOK, ADIM])?,
                        a_gate_mlp: bf(ctx, &d, "a_gate_mlp.bin", &[ATOK, ADIM])?,
                    }
                };
                layer_mod_s.push(t_mod.elapsed().as_secs_f64());
                Ok(m)
            })?
        };
        if !broadcast {
            bytes_read += (30 * (6 * VTOK * VDIM + 6 * ATOK * ADIM) * 2) as u64;
        }
        let t_save = Instant::now();
        save(&self.ctx, &x_v, &dir.join("v_final.bin"))?;
        save(&self.ctx, &x_a, &dir.join("a_final.bin"))?;
        let save_s = t_save.elapsed().as_secs_f64();
        let total_s = t_step.elapsed().as_secs_f64();
        let bytes_written = ((VTOK * VDIM + ATOK * ADIM) * 2) as u64;
        let layer_mod: f64 = layer_mod_s.iter().sum();
        let layers_s = walls.iter().sum::<f64>() - layer_mod;
        let layer_s = walls
            .iter()
            .zip(layer_mod_s.iter())
            .map(|(w, m)| w - m)
            .collect::<Vec<_>>();
        Ok(StepTimings {
            read_input_s,
            total_s,
            mod_prepare_s: pre_mod_s + layer_mod,
            layers_s,
            save_s,
            bytes_read,
            bytes_written,
            layer_s,
            mod_s: layer_mod_s,
        })
    }

    fn compute_device(&self, mut x_v: Tensor, mut x_a: Tensor,
                      vm: &[Tensor], am: &[Tensor], profile: bool) -> Result<(Tensor, Tensor)> {
        let mut prof = OpProf::new(profile);
        {
            let ctx = &self.ctx;
            let sh = &self.sh;
            self.run_layers(&mut x_v, &mut x_a, false, &mut prof, |lw, _| {
                let mv = &lw.v.mods;
                let ma = &lw.a.mods;
                let v_scale_sum = bias_bf16(ctx, &vm[1], Some(&mv[1]))?;
                let v_scale = bias_bf16(ctx, &v_scale_sum, Some(&sh.v_ones))?;
                let a_scale_sum = bias_bf16(ctx, &am[1], Some(&ma[1]))?;
                let a_scale = bias_bf16(ctx, &a_scale_sum, Some(&sh.a_ones))?;
                let v_scale_mlp_sum = bias_bf16(ctx, &vm[4], Some(&mv[4]))?;
                let v_scale_mlp = bias_bf16(ctx, &v_scale_mlp_sum, Some(&sh.v_ones))?;
                let a_scale_mlp_sum = bias_bf16(ctx, &am[4], Some(&ma[4]))?;
                let a_scale_mlp = bias_bf16(ctx, &a_scale_mlp_sum, Some(&sh.a_ones))?;
                Ok(Mod12 {
                    v_shift: bias_bf16(ctx, &vm[0], Some(&mv[0]))?,
                    v_scale,
                    v_gate: bias_bf16(ctx, &vm[2], Some(&mv[2]))?,
                    v_shift_mlp: bias_bf16(ctx, &vm[3], Some(&mv[3]))?,
                    v_scale_mlp,
                    v_gate_mlp: bias_bf16(ctx, &vm[5], Some(&mv[5]))?,
                    a_shift: bias_bf16(ctx, &am[0], Some(&ma[0]))?,
                    a_scale,
                    a_gate: bias_bf16(ctx, &am[2], Some(&ma[2]))?,
                    a_shift_mlp: bias_bf16(ctx, &am[3], Some(&ma[3]))?,
                    a_scale_mlp,
                    a_gate_mlp: bias_bf16(ctx, &am[5], Some(&ma[5]))?,
                })
            })?;
        }
        prof.finish(&self.ctx)?;
        Ok((x_v, x_a))
    }

    fn graph_device(&self, x_v: &Tensor, x_a: &Tensor, vm: &[Tensor], am: &[Tensor]) -> Result<(Tensor, Tensor)> {
        use apxinf_core::Graph;
        let mut state = self.graph_state.borrow_mut();
        let all: Vec<&Tensor> = std::iter::once(x_v).chain(std::iter::once(x_a))
            .chain(vm.iter())
            .chain(am.iter())
            .collect();
        if state.is_none() {
            if self.profile_ops {
                return Err("Graph requires APXINF_OPENWAM_PROFILE_OPS off".into());
            }
            let t = Instant::now();
            let mut inputs = Vec::new();
            for src in &all {
                let src_b = MusaBuffer::from_tensor(src)?;
                let b = MusaBuffer::alloc_on(&self.ctx, src_b.len())?;
                b.copy_from_device_async(&src_b, src_b.len(), self.ctx.stream())?;
                inputs.push(b.as_tensor(src.shape().clone(), src.dtype())?);
            }
            let session = apxinf_musa::ExecutionSession::with_capacity(2 * 1024 * 1024 * 1024, self.ctx.device_id())?;
            let compute = || {
                self.compute_device(
                    inputs[0].clone(),
                    inputs[1].clone(),
                    &inputs[2..8],
                    &inputs[8..14],
                    false
                )
            };
            let warm = session.prepare(|| compute().map_err(|e| apxinf_core::Error::Other(e.to_string())))?;
            self.ctx.synchronize()?;
            drop(warm);
            let prepare_s = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let mut outputs = None;
            let graph = apxinf_musa::capture(self.ctx.clone(), || {
                outputs = Some(session.run(|| compute().map_err(|e| apxinf_core::Error::Other(e.to_string())))?);
                Ok(())
            })?;
            eprintln!("OPENWAM_GRAPH captured prepare_s={prepare_s:.6} capture_s={:.6}", t.elapsed().as_secs_f64());
            *state = Some(StepGraph {
                graph,
                inputs,
                outputs: outputs.unwrap(),
                _session: session,
                replays: 0
            });
        }
        let st = state.as_mut().unwrap();
        for (dst, src) in st.inputs.iter().zip(all) {
            let src = MusaBuffer::from_tensor(src)?;
            MusaBuffer::from_tensor(dst)?.copy_from_device_async(&src, src.len(), self.ctx.stream())?;
        }
        st.graph.replay()?;
        self.ctx.synchronize()?;
        st.replays += 1;
        if st.replays <= 2 {
            eprintln!("OPENWAM_GRAPH replay={} inputs_refreshed=14", st.replays);
        }
        Ok((st.outputs.0.clone(), st.outputs.1.clone()))
    }

    /// Device-pointer step used by the in-process C ABI. `x_v`/`x_a` and the
    /// six time_mod tensors are already resident; results are copied D2D into
    /// the caller's output buffers.
    ///
    /// # Safety
    ///
    /// `out_v`/`out_a` must point to at least `VTOK*VDIM*2` and
    /// `ATOK*ADIM*2` bytes of valid device memory on this chain's device, and
    /// must not alias any input tensor.
    #[allow(unused_unsafe)]
    pub unsafe fn step_device(
        &self,
        x_v: Tensor,
        x_a: Tensor,
        vm: &[Tensor],
        am: &[Tensor],
        out_v: *mut c_void,
        out_a: *mut c_void,
    ) -> Result<()> {
        if vm.len() != 6 || am.len() != 6 {
            return Err("expected six video/action modulation tensors".into());
        }
        for (tensor, dims) in std::iter::once((&x_v, [VTOK, VDIM]))
            .chain(std::iter::once((&x_a, [ATOK, ADIM])))
            .chain(vm.iter().map(|t| (t, [VTOK, VDIM])))
            .chain(am.iter().map(|t| (t, [ATOK, ADIM])))
        {
            if tensor.shape().dims() != dims
                || tensor.dtype() != DType::BF16
                || tensor.device() != apxinf_core::Device::Musa(self.ctx.device_id())
            {
                return Err("step_device input shape/dtype/device mismatch".into());
            }
        }
        if std::env::var("APXINF_OPENWAM_GRAPH").as_deref() == Ok("1") {
            let (v, a) = self.graph_device(&x_v, &x_a, vm, am)?;
            unsafe {
                self.copy_tensor_to_device_ptr(&v, out_v)?;
                self.copy_tensor_to_device_ptr(&a, out_a)?;
            }
            return Ok(());
        }
        let (x_v, x_a) = self.compute_device(x_v, x_a, vm, am, self.profile_ops)?;
        self.ctx.synchronize()?;
        unsafe {
            self.copy_tensor_to_device_ptr(&x_v, out_v)?;
            self.copy_tensor_to_device_ptr(&x_a, out_a)?;
        }
        Ok(())
    }
}

fn save(ctx: &MusaContext, t: &Tensor, p: &Path) -> Result<()> {
    ctx.synchronize()?;
    let b = MusaBuffer::from_tensor(t)?;
    let mut bytes = vec![0u8; b.len()];
    b.copy_to_host(&mut bytes)?;
    std::fs::write(p, bytes)?;
    Ok(())
}
