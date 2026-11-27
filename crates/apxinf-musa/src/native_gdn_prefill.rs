//! GPU chunk GDN through a standalone generated MUSA provider.
//! No external inference runtime or host tensor computation is involved.
use std::ffi::{c_void, CStr};
use std::collections::HashSet;
use std::sync::Mutex;
use apxinf_core::{DType, Device, Shape, Tensor};
use crate::{MusaBuffer, MusaContext, native_gdn::Library};

type Version = unsafe extern "C" fn() -> i32;
type Launch = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const c_void, *const c_void,
    *const c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32,
    *mut c_void,
) -> i32;

/// Owns device code until queued work has completed on every served device.
pub struct NativeGdnPrefill {
    _library: Library,
    launch: Launch,
    fp32_kkt_storage: bool,
    pending_devices: Mutex<HashSet<usize>>,
}

impl NativeGdnPrefill {
    pub fn load(path: &str) -> Result<Self, String> {
        let library = Library::open(path)?;
        let version = library.symbol(CStr::from_bytes_with_nul(b"apxinf_qwen38_prefill_abi_version\0").unwrap())?;
        let launch = library.symbol(CStr::from_bytes_with_nul(b"apxinf_qwen38_prefill_launch\0").unwrap())?;
        // SAFETY: the explicitly selected native provider implements the C ABI.
        let version: Version = unsafe { std::mem::transmute(version) };
        let abi = unsafe { version() };
        if !matches!(abi,1|2) { return Err(format!("unsupported chunk GDN ABI {abi}")); }
        let launch: Launch = unsafe { std::mem::transmute(launch) };
        Ok(Self { _library: library, launch, fp32_kkt_storage:abi==2, pending_devices: Mutex::new(HashSet::new()) })
    }

    /// Normalized Q/K, BF16-rounded beta, natural log-decay, FP32 VK state.
    /// Enqueues on the context stream. Workspace reuse is ordered on that same
    /// stream; dropping this provider waits before unloading its device code.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, ctx: &MusaContext, q: &Tensor, k: &Tensor, v: &Tensor,
        log_decay: &Tensor, beta: &Tensor, initial: &Tensor,
        output: &mut Tensor, final_state: &mut Tensor) -> Result<(), String> {
        let shape = k.shape().dims();
        if shape.len()!=4 || shape[0]!=1 || !(1..=262144).contains(&shape[1]) || shape[2..]!=[16,128] {
            return Err("chunk GDN K must be [1,tokens<=262144,16,128]".into());
        }
        let n = shape[1];
        let mut pointers = Vec::new();
        for (name,tensor,shape,dtype) in [
            ("Q",q,vec![1,n,16,128],DType::BF16),
            ("K",k,vec![1,n,16,128],DType::BF16),
            ("V",v,vec![1,n,48,128],DType::BF16),
            ("log_decay",log_decay,vec![1,n,48],DType::F32),
            ("beta",beta,vec![1,n,48],DType::F32),
            ("initial",initial,vec![1,48,128,128],DType::F32),
            ("output",&*output,vec![1,n,48,128],DType::BF16),
            ("final",&*final_state,vec![1,48,128,128],DType::F32),
        ] {
            if tensor.shape().dims()!=shape || tensor.dtype()!=dtype || tensor.device()!=Device::Musa(ctx.device_id()) {
                return Err(format!("invalid chunk GDN {name}; expected {dtype:?} {shape:?} on context device"));
            }
            pointers.push(MusaBuffer::from_tensor(tensor).map_err(|e|e.to_string())?.ptr());
        }
        // Reject overlapping ranges, including differently offset views. The
        // generated kernel marks inputs/outputs restrict and streams state.
        for out in 6..8 {
            let out_size = if out==6 {n*48*128*2} else {48*128*128*4};
            for other in 0..out {
                let other_size = match other {0|1=>n*16*128*2,2|6=>n*48*128*2,3|4=>n*48*4,_=>48*128*128*4};
                let a = pointers[out] as usize;
                let b = pointers[other] as usize;
                if a < b+other_size && b < a+out_size {
                    return Err("chunk GDN output/state must not overlap any input or each other".into());
                }
            }
        }
        let a = ctx.allocate_output(Shape::new(vec![1,n,48,64]),if self.fp32_kkt_storage {DType::F32}else{DType::BF16}).map_err(|e|e.to_string())?;
        let g = ctx.allocate_output(Shape::new(vec![1,n,48]),DType::F32).map_err(|e|e.to_string())?;
        let ap = MusaBuffer::from_tensor(&a).map_err(|e|e.to_string())?.ptr();
        let gp = MusaBuffer::from_tensor(&g).map_err(|e|e.to_string())?.ptr();
        self.pending_devices.lock().map_err(|_|"chunk GDN device tracking poisoned")?.insert(ctx.device_id());
        // SAFETY: validated buffers have no mutable aliases. Scratch is owned by
        // the context's stream-ordered allocator (or synchronous musaFree).
        // Provider Drop waits for work before unloading its device code.
        let status = unsafe { (self.launch)(pointers[0],pointers[1],pointers[2],pointers[3],pointers[4],pointers[5],ap,gp,pointers[6],pointers[7],n as i32,ctx.stream().handle()) };
        if status!=0 {
            let completed=ctx.synchronize().map_err(|e|e.to_string());
            return Err(format!("chunk GDN launch failed: MUSA status {status}; completion={completed:?}"));
        }
        Ok(())
    }
}

#[cfg(apxinf_musa_available)]
impl Drop for NativeGdnPrefill {
    fn drop(&mut self) {
        let devices=match self.pending_devices.get_mut() {
            Ok(devices)=>devices,
            Err(poisoned)=>poisoned.into_inner(),
        };
        // SAFETY: providers may be shared across contexts/devices. Preserve the
        // caller's current device and complete each device before dlclose.
        unsafe {
            let mut previous=0;
            let restore=crate::ffi::musa::musaGetDevice(&mut previous)==0;
            for &device in devices.iter() {
                if crate::ffi::musa::musaSetDevice(device as i32)==0 {
                    let _=crate::ffi::musa::musaDeviceSynchronize();
                }
            }
            if restore {let _=crate::ffi::musa::musaSetDevice(previous);}
        }
    }
}
