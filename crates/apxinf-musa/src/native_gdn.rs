//! Optional loader for the experimentally validated MATE GDN native launcher.
//!
//! Uses a packaged Qwen3.8 bundle, with an explicit environment override.
//! It owns the `dlopen` handle for the lifetime of queued launches and always
//! uses the context's current stream, including graph-capture streams.
//! `mate_native_launch` consumes caller-normalized BF16 Q/K. The incompatible
//! `mate_native_launch_raw_qk` consumes raw BF16 Q/K and normalizes in FP32
//! registers. Libraries exporting both entrypoints are rejected.

use std::ffi::{c_void, CStr, CString};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool,Ordering};

use apxinf_core::{DType, Device, Tensor};

use crate::{MusaBuffer, MusaContext};
use crate::kernels::qwen38;

const SYMBOL: &CStr = c"mate_native_launch";

#[cfg(unix)]
pub(crate) struct Library(NonNull<c_void>);

#[cfg(unix)]
impl Library {
    pub(crate) fn open(path: &str) -> Result<Self, String> {
        let path = CString::new(path).map_err(|_| "native GDN library path contains NUL".to_string())?;
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        NonNull::new(handle)
            .map(Library)
            .ok_or_else(|| unsafe { last_dl_error() })
    }

    pub(crate) fn symbol(&self, name: &CStr) -> Result<*mut c_void, String> {
        unsafe { dl_symbol(self.0.as_ptr(), name) }
    }
}

#[cfg(unix)]
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { libc::dlclose(self.0.as_ptr()); }
    }
}

#[cfg(unix)]
unsafe fn last_dl_error() -> String {
    let error = libc::dlerror();
    if error.is_null() {
        "dlopen failed without a loader diagnostic".to_string()
    } else {
        CStr::from_ptr(error).to_string_lossy().into_owned()
    }
}

#[cfg(unix)]
unsafe fn dl_symbol(handle: *mut c_void, name: &CStr) -> Result<*mut c_void, String> {
    libc::dlerror();
    let symbol = libc::dlsym(handle, name.as_ptr());
    if symbol.is_null() {
        Err(last_dl_error())
    } else {
        Ok(symbol)
    }
}

#[cfg(not(unix))]
pub(crate) struct Library;

#[cfg(not(unix))]
impl Library {
    pub(crate) fn open(_path: &str) -> Result<Self, String> {
        Err("native GDN loader is only supported on Unix".to_string())
    }
    pub(crate) fn symbol(&self, _name: &CStr) -> Result<*mut c_void, String> {
        unreachable!()
    }
}

type LaunchFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    i32,
    *mut c_void,
) -> i32;

/// A native Qwen3.8 GDN launcher selected from a bundle or explicit override.
///
/// The `Library` is held until this object is dropped. Callers must keep this
/// object alive while queued work or captured graphs can invoke the symbol.
pub struct NativeGdnLauncher {
    _library: Option<Library>,
    launch: Option<LaunchFn>,
    device_id: usize,
    pending: AtomicBool,
    internal_qk_norm: bool,
}

impl NativeGdnLauncher {
    /// Load `mate_native_launch` from an explicit override or installed bundle.
    /// Return `None` when neither is available.
    pub fn from_env(device_id: usize) -> Result<Option<Self>, String> {
        if std::env::var_os("APXINF_MUSA_NATIVE_GDN_LIB").is_some_and(|path|path=="builtin") {
            return Ok(Some(Self { _library: None, launch: None, device_id, pending: AtomicBool::new(false), internal_qk_norm:false }));
        }
        let Some(path)=crate::qwen38_bundle::library(crate::qwen38_bundle::Kernel::GdnDecode)? else {return Ok(None);};
        let path = path
            .to_str()
            .ok_or_else(|| "native GDN library path is not valid UTF-8".to_string())?;
        let library = Library::open(path)?;
        let (symbol,internal_qk_norm)=match (library.symbol(c"mate_native_launch_raw_qk"),library.symbol(SYMBOL)) {
            (Ok(_),Ok(_))=>return Err("ambiguous raw and normalized Q/K native GDN entrypoints".into()),
            (Ok(raw),Err(_))=>(raw,true),
            (Err(_),Ok(legacy))=>(legacy,false),
            (Err(raw),Err(legacy))=>return Err(format!("native GDN entrypoints missing: {raw}; {legacy}")),
        };
        // SAFETY: the adapter contract fixes the exported C ABI and symbol is
        // checked by dlsym before this cast. The library remains owned above.
        let launch = unsafe { std::mem::transmute::<*mut c_void, LaunchFn>(symbol) };
        Ok(Some(Self { _library: Some(library), launch: Some(launch), device_id, pending: AtomicBool::new(false), internal_qk_norm }))
    }

    /// Raw entrypoints normalize inside the kernel without a BF16 intermediate.
    pub fn requires_raw_qk(&self)->bool {self.internal_qk_norm}

    pub fn device_id(&self) -> usize { self.device_id }

    /// Launch the fixed Qwen3.8 geometry asynchronously on `ctx.stream()`.
    pub fn launch(
        &self,
        ctx: &MusaContext,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        a_log: &Tensor,
        a: &Tensor,
        dt_bias: &Tensor,
        b: &Tensor,
        state: &mut Tensor,
        output: &mut Tensor,
    ) -> Result<(), String> {
        if ctx.device_id() != self.device_id {
            return Err(format!("native GDN device mismatch: loader={}, context={}", self.device_id, ctx.device_id()));
        }
        require(q, DType::BF16, &[16, 128], "q")?;
        require(k, DType::BF16, &[16, 128], "k")?;
        require(v, DType::BF16, &[48, 128], "v")?;
        require(a_log, DType::F32, &[48], "A_log")?;
        require(a, DType::BF16, &[48], "a")?;
        require(dt_bias, DType::F32, &[48], "dt_bias")?;
        require(b, DType::BF16, &[48], "b")?;
        require(state, DType::F32, &[48, 128, 128], "state")?;
        require(output, DType::BF16, &[48, 128], "output")?;
        for (name, tensor) in [("q", q), ("k", k), ("v", v), ("A_log", a_log), ("a", a), ("dt_bias", dt_bias), ("b", b), ("state", state), ("output", output)] {
            if tensor.device() != Device::Musa(self.device_id) {
                return Err(format!("native GDN {name} is on the wrong device"));
            }
        }
        if self.launch.is_none() { return qwen38::gdn_mate_step(ctx, state, q, k, v, a_log, a, dt_bias, b, output).map_err(|e| e.to_string()); }
        let q = MusaBuffer::from_tensor(q).map_err(|e| format!("q buffer: {e}"))?;
        let k = MusaBuffer::from_tensor(k).map_err(|e| format!("k buffer: {e}"))?;
        let v = MusaBuffer::from_tensor(v).map_err(|e| format!("v buffer: {e}"))?;
        let a_log = MusaBuffer::from_tensor(a_log).map_err(|e| format!("A_log buffer: {e}"))?;
        let a = MusaBuffer::from_tensor(a).map_err(|e| format!("a buffer: {e}"))?;
        let dt_bias = MusaBuffer::from_tensor(dt_bias).map_err(|e| format!("dt_bias buffer: {e}"))?;
        let b = MusaBuffer::from_tensor(b).map_err(|e| format!("b buffer: {e}"))?;
        let state = MusaBuffer::from_tensor(state).map_err(|e| format!("state buffer: {e}"))?;
        let output = MusaBuffer::from_tensor(output).map_err(|e| format!("output buffer: {e}"))?;
        self.pending.store(true,Ordering::Relaxed);
        // SAFETY: every buffer is validated above, the library is retained by
        // self, and the stream belongs to the same context/device. Drop waits
        // before unloading queued device code.
        let status = unsafe { (self.launch.unwrap())(q.ptr(), k.ptr(), v.ptr(), a_log.ptr(), a.ptr(), dt_bias.ptr(), b.ptr(), state.ptr(), output.ptr(), 1, ctx.stream().handle()) };
        if status == 0 { Ok(()) } else { Err(format!("native GDN launcher returned status {status}")) }
    }
}

impl Drop for NativeGdnLauncher {
    fn drop(&mut self) {
        if self._library.is_none() || !self.pending.load(Ordering::Relaxed){return;}
        // SAFETY: the launcher is bound to this device. Complete outstanding
        // work before Library drops, then restore the caller's device.
        #[cfg(apxinf_musa_available)]
        unsafe {
            let mut previous=0;
            let restore=crate::ffi::musa::musaGetDevice(&mut previous)==0;
            if crate::ffi::musa::musaSetDevice(self.device_id as i32)==0 {
                let _=crate::ffi::musa::musaDeviceSynchronize();
            }
            if restore{let _=crate::ffi::musa::musaSetDevice(previous);}
        }
    }
}

fn require(tensor: &Tensor, dtype: DType, shape: &[usize], name: &str) -> Result<(), String> {
    if tensor.dtype() != dtype || tensor.shape().dims() != shape {
        return Err(format!("native GDN {name}: expected {dtype:?} {shape:?}, got {:?} {:?}", tensor.dtype(), tensor.shape().dims()));
    }
    Ok(())
}
