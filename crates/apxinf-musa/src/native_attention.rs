//! Standalone BF16 GQA provider with suffix-aligned causal masking.
use std::ffi::{c_void,CStr};
use std::{cell::RefCell,collections::BTreeSet};
use apxinf_core::{DType,Device,Shape,Tensor};
use crate::{MusaBuffer,MusaContext,native_gdn::Library};
type Version=unsafe extern "C" fn()->i32;
type Launch=unsafe extern "C" fn(*const c_void,*const c_void,*const c_void,*mut c_void,i32,i32,*mut c_void)->i32;
type LaunchV2=unsafe extern "C" fn(*const c_void,*const c_void,*const c_void,*mut c_void,*mut c_void,i32,i32,*mut c_void)->i32;
type ScratchFloats=unsafe extern "C" fn(i32,i32)->u64;
enum Launcher { V1(Launch), V2(LaunchV2), V3(LaunchV2,ScratchFloats) }

/// Native online softmax attention. ABI v2/v3 are stream ordered; library teardown
/// waits for every device it served before unloading executable kernel code.
pub struct NativeAttention { _library:Library, launch:Launcher, pending_devices:RefCell<BTreeSet<usize>> }
impl NativeAttention {
    pub fn load(path:&str)->Result<Self,String> {
        let library=Library::open(path)?;
        let version=library.symbol(CStr::from_bytes_with_nul(b"apxinf_qwen38_attention_abi_version\0").unwrap())?;
        // SAFETY: explicitly selected provider implements these C signatures.
        let version:Version=unsafe{std::mem::transmute(version)};
        let abi=unsafe{version()};
        let launch=match abi {
            1=>{
                let symbol=library.symbol(CStr::from_bytes_with_nul(b"apxinf_qwen38_attention_launch\0").unwrap())?;
                // SAFETY: ABI v1 declares this exact signature.
                Launcher::V1(unsafe{std::mem::transmute::<*mut c_void,Launch>(symbol)})
            },
            2=>{
                let symbol=library.symbol(CStr::from_bytes_with_nul(b"apxinf_qwen38_attention_launch_v2\0").unwrap())?;
                // SAFETY: ABI v2 adds caller-owned FP32 [1,24,nq] LSE scratch.
                Launcher::V2(unsafe{std::mem::transmute::<*mut c_void,LaunchV2>(symbol)})
            },
            3 | 4=>{
                let launch=library.symbol(CStr::from_bytes_with_nul(b"apxinf_qwen38_attention_launch_v3\0").unwrap())?;
                let scratch=library.symbol(CStr::from_bytes_with_nul(b"apxinf_qwen38_attention_scratch_floats\0").unwrap())?;
                // SAFETY: ABI v3 declares a launch and a pure scratch-size query.
                Launcher::V3(unsafe{std::mem::transmute::<*mut c_void,LaunchV2>(launch)},
                             unsafe{std::mem::transmute::<*mut c_void,ScratchFloats>(scratch)})
            },
            _=>return Err(format!("unsupported attention ABI {abi}")),
        };
        Ok(Self{_library:library,launch,pending_devices:RefCell::new(BTreeSet::new())})
    }
    /// Q is the suffix of K/V: absolute query positions are nk-nq .. nk-1.
    /// ABI v1 retains its synchronous contract. ABI v2/v3 queue onto the context
    /// stream; caller-owned tensors use its stream-ordered allocator. Drop
    /// completes pending device work before releasing the library.
    pub fn run(&self,ctx:&MusaContext,q:&Tensor,k:&Tensor,v:&Tensor,out:&mut Tensor)->Result<(),String> {
        let qd=q.shape().dims(); let kd=k.shape().dims();
        if qd.len()!=4 || kd.len()!=4 || qd[0]!=1 || kd[0]!=1 || qd[2..]!=[24,256] || kd[2..]!=[4,256]
            || qd[1]==0 || qd[1]>kd[1] || kd[1]>262144 {
            return Err("attention expects Q [1,nq,24,256], K/V [1,nk,4,256], 1<=nq<=nk<=262144".into());
        }
        if v.shape().dims()!=kd || out.shape().dims()!=qd {return Err("attention V/output shapes mismatch".into());}
        let mut ptrs=Vec::new();
        for t in [q,k,v,&*out] {
            if t.dtype()!=DType::BF16 || t.device()!=Device::Musa(ctx.device_id()) {
                return Err("attention operands must be BF16 on context device".into());
            }
            let b=MusaBuffer::from_tensor(t).map_err(|e|e.to_string())?;
            ptrs.push(b.ptr());
        }
        let output_start=ptrs[3] as usize;
        let output_end=output_start+out.numel()*2;
        for (ptr,t) in ptrs[..3].iter().zip([q,k,v]) {
            let start=*ptr as usize;
            if output_start<start+t.numel()*2 && start<output_end {return Err("attention output overlaps input".into());}
        }
        // SAFETY: shapes/devices/aliasing validated; all storage and code live
        // until synchronization even when the native launch reports failure.
        let scratch_floats=match &self.launch {
            Launcher::V1(_)=>0,
            Launcher::V2(_)=>24*qd[1],
            Launcher::V3(_,query)=>{
                // SAFETY: sizes are validated above; query does not enqueue work.
                let count=unsafe{query(qd[1] as i32,kd[1] as i32)};
                let count=usize::try_from(count).map_err(|_|"attention scratch size overflow")?;
                if count<24*qd[1] || count>24*262144*257 {
                    return Err("invalid attention scratch size".into());
                }
                count
            },
        };
        let lse=if scratch_floats>0 {
            Some(ctx.allocate_output(Shape::new(vec![scratch_floats]),DType::F32).map_err(|e|e.to_string())?)
        }else{None};
        let status=match &self.launch {
            Launcher::V1(launch)=>unsafe{launch(ptrs[0],ptrs[1],ptrs[2],ptrs[3],qd[1] as i32,kd[1] as i32,ctx.stream().handle())},
            Launcher::V2(launch)|Launcher::V3(launch,_)=>{
                self.pending_devices.borrow_mut().insert(ctx.device_id());
                let scratch=MusaBuffer::from_tensor(lse.as_ref().unwrap()).map_err(|e|e.to_string())?;
                unsafe{launch(ptrs[0],ptrs[1],ptrs[2],ptrs[3],scratch.ptr(),qd[1] as i32,kd[1] as i32,ctx.stream().handle())}

            },
        };
        let done=if status!=0||matches!(self.launch,Launcher::V1(_)) {
            ctx.synchronize().map_err(|e|e.to_string())
        }else {Ok(())};
        if status!=0 {return Err(format!("attention launch failed: {status}; completion={done:?}"));}
        done
    }
}
#[cfg(apxinf_musa_available)]
impl Drop for NativeAttention {
    fn drop(&mut self) {
        if self.pending_devices.get_mut().is_empty(){return;}
        // SAFETY: this runs before `_library` drops. Primary device contexts
        // remain valid even if the caller's stream has already been destroyed.
        // Restore the caller's device after waiting on every touched device.
        unsafe {
            let mut previous=-1;
            crate::ffi::musa::musaGetDevice(&mut previous);
            for &device in self.pending_devices.get_mut().iter() {
                if crate::ffi::musa::musaSetDevice(device as i32)==0 {
                    let status=crate::ffi::musa::musaDeviceSynchronize();
                    if status!=0 {eprintln!("attention provider teardown: {}",crate::ffi::runtime_error(status));}
                }
            }
            if previous>=0 {crate::ffi::musa::musaSetDevice(previous);}
        }
    }
}
