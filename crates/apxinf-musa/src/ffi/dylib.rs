//! ELF module location used to find packaged kernel assets beside an extension.
use std::ffi::{c_char,c_int,c_void};
#[repr(C)]
pub(crate) struct DlInfo {
    pub filename:*const c_char,
    pub base:*mut c_void,
    pub symbol:*const c_char,
    pub address:*mut c_void,
}
#[link(name="dl")]
unsafe extern "C" {
    pub(crate) fn dladdr(address:*const c_void,info:*mut DlInfo)->c_int;
}
