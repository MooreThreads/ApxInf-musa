//! Relocatable Qwen3.8 native kernel assets. No compiler or Python at inference.
use std::path::{Component, Path, PathBuf};
use serde::Deserialize;

pub const DIRECTORY: &str = "apxinf-kernels/qwen38-mp31";
#[derive(Clone, Copy)]
pub enum Kernel { GdnDecode, GdnPrefill, Attention }
impl Kernel {
    fn environment(self) -> &'static str {
        match self {
            Self::GdnDecode => "APXINF_MUSA_NATIVE_GDN_LIB",
            Self::GdnPrefill => "APXINF_QWEN38_PREFILL_LIB",
            Self::Attention => "APXINF_QWEN38_ATTENTION_LIB",
        }
    }
}
#[derive(Deserialize)]
struct Manifest { schema: u32, target: String, libraries: Libraries, tactics: String }
#[derive(Deserialize)]
struct Libraries { gdn_decode: String, gdn_prefill: String, attention: String }

/// A complete deployment bundle. Explicit per-provider overrides still win.
pub struct Bundle { directory: PathBuf, manifest: Manifest }
impl Bundle {
    pub fn load(directory: &Path) -> Result<Self, String> {
        let file=directory.join("bundle.json");
        let manifest:Manifest=serde_json::from_slice(&std::fs::read(&file).map_err(|e|format!("{}: {e}",file.display()))?)
            .map_err(|e|format!("{}: {e}",file.display()))?;
        if manifest.schema!=1 || manifest.target!="mp31" {
            return Err(format!("unsupported Qwen3.8 bundle schema/target in {}",file.display()));
        }
        for name in [&manifest.libraries.gdn_decode,&manifest.libraries.gdn_prefill,&manifest.libraries.attention,&manifest.tactics] {
            if name.is_empty() || Path::new(name).components().any(|c|!matches!(c,Component::Normal(_))) {
                return Err(format!("bundle asset must be a relative child path: {name:?}"));
            }
            if !directory.join(name).is_file() {
                return Err(format!("missing Qwen3.8 bundle asset: {}",directory.join(name).display()));
            }
        }
        let directory=directory.canonicalize().map_err(|e|format!("{}: {e}",directory.display()))?;
        Ok(Self {directory,manifest})
    }
    pub fn library(&self,kernel:Kernel)->PathBuf {
        self.directory.join(match kernel {
            Kernel::GdnDecode=>&self.manifest.libraries.gdn_decode,
            Kernel::GdnPrefill=>&self.manifest.libraries.gdn_prefill,
            Kernel::Attention=>&self.manifest.libraries.attention,
        })
    }
    pub fn tactics(&self)->PathBuf {self.directory.join(&self.manifest.tactics)}
}

fn discover_at(module:Option<&Path>,executable:Option<&Path>)->Result<Option<Bundle>,String> {
    for base in [module,executable].into_iter().flatten() {
        let Some(parent)=base.parent() else {continue};
        let mut roots=vec![parent.join(DIRECTORY)];
        // Cargo integration-test binaries live one directory below their profile.
        if parent.file_name().is_some_and(|name|name=="deps") {
            if let Some(profile)=parent.parent(){roots.push(profile.join(DIRECTORY));}
        }
        for directory in roots {
            if directory.exists(){return Bundle::load(&directory).map(Some);}
        }
    }
    Ok(None)
}

/// Discover assets next to the backend module (Python extension) or executable.
/// A configured but incomplete bundle is an error, rather than a silent fallback.
pub fn discover()->Result<Option<Bundle>,String> {
    if let Some(directory)=std::env::var_os("APXINF_QWEN38_KERNEL_DIR") {
        return Bundle::load(Path::new(&directory)).map(Some);
    }
    let module=module_path();
    let executable=std::env::current_exe().ok();
    discover_at(module.as_deref(),executable.as_deref())
}

/// Resolve a legacy explicit library override, then the deployment bundle.
pub fn library(kernel:Kernel)->Result<Option<PathBuf>,String> {
    if let Some(path)=std::env::var_os(kernel.environment()) {
        let path=PathBuf::from(path);
        if !path.is_file(){return Err(format!("{} points to a missing library: {}",kernel.environment(),path.display()));}
        return Ok(Some(path));
    }
    Ok(discover()?.map(|bundle|bundle.library(kernel)))
}

#[inline(never)]
fn module_path()->Option<PathBuf> {
    #[cfg(all(target_os="linux",apxinf_musa_available))]
    {
        use std::ffi::{c_void,CStr};
        use std::os::unix::ffi::OsStrExt;
        let mut info=crate::ffi::dylib::DlInfo {filename:std::ptr::null(),base:std::ptr::null_mut(),symbol:std::ptr::null(),address:std::ptr::null_mut()};
        // SAFETY: dladdr receives a live function address and writable ABI struct.
        if unsafe {crate::ffi::dylib::dladdr(module_path as *const () as *const c_void,&mut info)}==0 || info.filename.is_null(){return None;}
        // SAFETY: a successful dladdr provides a loader-owned NUL-terminated path.
        let name=unsafe{CStr::from_ptr(info.filename)};
        return Some(PathBuf::from(std::ffi::OsStr::from_bytes(name.to_bytes())));
    }
    #[cfg(not(all(target_os="linux",apxinf_musa_available)))]
    None
}

pub fn configure_serving_tuning(
    ctx: &crate::MusaContext,
    mode: crate::tuning::TuningMode,
    databases: &[crate::tuning::TuningDb],
    paths: Option<crate::tuning::TuningPaths>,
) -> apxinf_core::Result<()> {
    crate::tuning::configure_with_fixed_bf16(
        ctx,
        mode,
        databases,
        paths,
        Some(((1, 5120, 17408), crate::tuning::Bf16Provider::Mublas)),
    )
}
