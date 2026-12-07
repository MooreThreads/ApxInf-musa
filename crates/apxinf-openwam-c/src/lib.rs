//! In-process C ABI for the OpenWAM 30-layer chain.
//!
//! Thin adapter over [`apxinf_model::musa_openwam_hybrid::OpenWamChain`]. The 30-layer body lives
//! in `apxinf-model::musa_openwam_hybrid`; this crate only
//! owns the C surface and the device-pointer copies.
//!
//! Python loads the cdylib with `ctypes`, passes torch MUSA `data_ptr()`
//! values, and receives the final hidden states in caller-provided device
//! buffers. The exported functions are a raw C boundary: pointer validity,
//! length, device and lifetime are the caller's contract. The Python wrapper
//! (`scripts/openwam/runtime.py`) checks dtype, shape, device,
//! contiguity, handle state and serialized use before entering this boundary.

use std::ffi::{c_char, c_void, CStr};
use std::path::Path;

use apxinf_core::Tensor;
use apxinf_model::musa_openwam_hybrid::{OpenWamChain, ADIM, ATOK, VDIM, VTOK};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn upload(chain: &OpenWamChain, ptr: *const c_void, dims: &[usize]) -> Result<Tensor> {
    // SAFETY: the C caller guarantees `ptr` points to `dims.product() * 2`
    // valid BF16 device bytes on chain's device and stays alive for the
    // synchronous copy.
    unsafe { chain.upload_device(ptr, dims) }
}

fn set_err(err: *mut c_char, err_len: usize, msg: &str) {
    if err.is_null() || err_len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
}

/// Load the chain from a weights directory. Returns null on failure.
#[no_mangle]
pub extern "C" fn openwam_load(
    root: *const c_char,
    device: i32,
    err: *mut c_char,
    err_len: usize,
) -> *mut OpenWamChain {
    if root.is_null() {
        set_err(err, err_len, "null weights root");
        return std::ptr::null_mut();
    }
    if device < 0 {
        set_err(err, err_len, "device index must be nonnegative");
        return std::ptr::null_mut();
    }
    let root = unsafe { CStr::from_ptr(root) };
    let root = match root.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_err(err, err_len, &format!("weights root is not UTF-8: {e}"));
            return std::ptr::null_mut();
        }
    };
    match OpenWamChain::load(Path::new(root), device as usize) {
        Ok(chain) => Box::into_raw(Box::new(chain)),
        Err(e) => {
            set_err(err, err_len, &e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// Run one step. `v_t`/`a_t` point to arrays of six device pointers.
/// Returns 0 on success, 1 on error.
#[no_mangle]
pub extern "C" fn openwam_step(
    handle: *mut OpenWamChain,
    v_x: *const c_void,
    a_x: *const c_void,
    v_t: *const *const c_void,
    a_t: *const *const c_void,
    out_v: *mut c_void,
    out_a: *mut c_void,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    if handle.is_null() || v_t.is_null() || a_t.is_null() || out_v.is_null() || out_a.is_null() {
        set_err(err, err_len, "null handle, pointer array, or output buffer");
        return 1;
    }
    let mut v_arr = [std::ptr::null(); 6];
    let mut a_arr = [std::ptr::null(); 6];
    unsafe {
        for j in 0..6 {
            v_arr[j] = *v_t.add(j);
            a_arr[j] = *a_t.add(j);
        }
        let chain = &*handle;
        let x_v = match upload(chain, v_x, &[VTOK, VDIM]) {
            Ok(t) => t,
            Err(e) => {
                set_err(err, err_len, &e.to_string());
                return 1;
            }
        };
        let x_a = match upload(chain, a_x, &[ATOK, ADIM]) {
            Ok(t) => t,
            Err(e) => {
                set_err(err, err_len, &e.to_string());
                return 1;
            }
        };
        let mut vm = Vec::with_capacity(6);
        let mut am = Vec::with_capacity(6);
        for j in 0..6 {
            match upload(chain, v_arr[j], &[VTOK, VDIM]) {
                Ok(t) => vm.push(t),
                Err(e) => {
                    set_err(err, err_len, &format!("v_t[{j}]: {e}"));
                    return 1;
                }
            }
            match upload(chain, a_arr[j], &[ATOK, ADIM]) {
                Ok(t) => am.push(t),
                Err(e) => {
                    set_err(err, err_len, &format!("a_t[{j}]: {e}"));
                    return 1;
                }
            }
        }
        match chain.step_device(x_v, x_a, &vm, &am, out_v, out_a) {
            Ok(()) => 0,
            Err(e) => {
                set_err(err, err_len, &e.to_string());
                1
            }
        }
    }
}

/// Bytes read from the weights tree at load time (initialisation, not per step).
#[no_mangle]
pub extern "C" fn openwam_weight_bytes(handle: *mut OpenWamChain) -> u64 {
    if handle.is_null() {
        return 0;
    }
    unsafe { (&*handle).weight_bytes() }
}

/// No persistent per-step state exists; kept for the load/infer/reset/close contract.
#[no_mangle]
pub extern "C" fn openwam_reset(handle: *mut OpenWamChain) -> i32 {
    if handle.is_null() { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn openwam_close(handle: *mut OpenWamChain) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_device_is_rejected_before_loading() {
        let root = b"/unused/weights\0";
        let mut err = [0 as c_char; 128];
        let handle = openwam_load(root.as_ptr().cast(), -1, err.as_mut_ptr(), err.len());
        assert!(handle.is_null());
        let message = unsafe { CStr::from_ptr(err.as_ptr()) }.to_str().unwrap();
        assert!(message.contains("nonnegative"));
    }

    #[test]
    fn null_root_is_rejected() {
        let mut err = [0 as c_char; 128];
        let handle = openwam_load(std::ptr::null(), 0, err.as_mut_ptr(), err.len());
        assert!(handle.is_null());
        assert!(err[0] != 0);
    }

    #[test]
    fn null_handle_step_is_rejected() {
        let mut err = [0 as c_char; 128];
        let rc = openwam_step(
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, 1);
        assert!(err[0] != 0);
    }

    #[test]
    fn null_pointer_arrays_are_rejected() {
        let mut err = [0 as c_char; 128];
        let dummy = 1 as *mut OpenWamChain;
        let rc = openwam_step(
            dummy,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        );
        // The null time_mod arrays are rejected before the handle is dereferenced.
        assert_eq!(rc, 1);
    }

    #[test]
    fn close_null_is_safe() {
        openwam_close(std::ptr::null_mut());
        assert_eq!(openwam_reset(std::ptr::null_mut()), 1);
        assert_eq!(openwam_weight_bytes(std::ptr::null_mut()), 0);
    }
}
