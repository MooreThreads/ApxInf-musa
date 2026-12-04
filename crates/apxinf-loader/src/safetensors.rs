//! SafeTensors format loader.
//!
//! Format spec:
//!   [8 bytes LE u64] header_size
//!   [header_size bytes] JSON metadata
//!   [rest of file] raw tensor data
//!
//! JSON header maps tensor name → { "dtype", "shape", "data_offsets": [start, end] }
//! Offsets are relative to the start of the data section (after the header).

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;

use bytemuck;
use apxinf_core::{DType, Device, Shape, Tensor};

use crate::config::ModelConfig;

/// A raw tensor entry from the SafeTensors JSON header.
#[derive(Debug, Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Load a SafeTensors file. Returns all tensors on CPU.
///
/// **BF16 tensors are upcast to F32 at load time.** This is the legacy path
/// used by TinyLlama (fp32 workspace). For the bf16 CUDA path (Qwen3-VL,
/// TinyLlama-bf16), use `load_native` which preserves the on-disk dtype.
///
/// # Returns
/// `(tensors, config_metadata)` — the tensor map and any metadata
/// key-value strings found in the `__metadata__` header entry.
pub fn load(path: &Path) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    load_impl(path, /* upcast_bf16 */ true)
}

/// Load a SafeTensors file preserving on-disk dtype (no BF16 → F32 upcast).
///
/// Use this when the target device is CUDA and you want native bf16
/// tensors (roughly halves memory + weight-streaming bandwidth vs the
/// upcasting `load()`). The returned tensors sit on CPU as bf16; call
/// your backend's `to_device` to move them.
pub fn load_native(
    path: &Path,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    load_impl(path, /* upcast_bf16 */ false)
}

/// Load either one SafeTensors file, a Hugging Face SafeTensors index, or a
/// checkpoint directory containing `model.safetensors.index.json`.
pub fn load_native_path(
    path: &Path,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    let resolved = resolve_checkpoint(path)?;
    if is_index(&resolved) {
        load_native_sharded(&resolved)
    } else {
        load_native(&resolved)
    }
}

/// List the SafeTensors files of a checkpoint without reading tensor data.
/// Accepts the same inputs as [`load_native_path`]; an index yields its shards
/// in name order, after the same shard-path checks.
pub fn safetensors_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    let resolved = resolve_checkpoint(path)?;
    if !is_index(&resolved) {
        return Ok(vec![resolved]);
    }
    let (_, shards) = read_index(&resolved)?;
    let parent = resolved.parent().unwrap_or_else(|| Path::new("."));
    Ok(shards.iter().map(|shard| parent.join(shard)).collect())
}

fn is_index(path: &Path) -> bool {
    path.extension().and_then(|value| value.to_str()) == Some("json")
}

/// Resolve a directory to its index or single SafeTensors file.
fn resolve_checkpoint(path: &Path) -> Result<PathBuf, String> {
    if path.is_dir() {
        let index = path.join("model.safetensors.index.json");
        if index.is_file() {
            return Ok(index);
        }
        let model = path.join("model.safetensors");
        if model.is_file() {
            return Ok(model);
        }
        let mut candidates = std::fs::read_dir(path)
            .map_err(|e| {
                format!(
                    "failed to read checkpoint directory {}: {e}",
                    path.display()
                )
            })?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|candidate| {
                candidate.extension().and_then(|value| value.to_str()) == Some("safetensors")
            })
            .collect::<Vec<_>>();
        candidates.sort();
        return match candidates.as_slice() {
            [only] => Ok(only.clone()),
            [] => Err(format!(
                "no SafeTensors model or index in {}",
                path.display()
            )),
            _ => Err(format!(
                "multiple SafeTensors files but no model.safetensors.index.json in {}",
                path.display()
            )),
        };
    }
    Ok(path.to_path_buf())
}

/// Parse an index and return its shard names after rejecting unsafe paths.
fn read_index(index_path: &Path) -> Result<(SafetensorsIndex, BTreeSet<String>), String> {
    let raw = std::fs::read_to_string(index_path)
        .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
    let index: SafetensorsIndex = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid SafeTensors index {}: {e}", index_path.display()))?;
    if index.weight_map.is_empty() {
        return Err(format!(
            "SafeTensors index {} has an empty weight_map",
            index_path.display()
        ));
    }
    let shards = index.weight_map.values().cloned().collect::<BTreeSet<_>>();
    for shard in &shards {
        let shard_path = Path::new(shard);
        if shard_path.is_absolute()
            || shard_path
                .components()
                .any(|component| matches!(component, Component::ParentDir))
        {
            return Err(format!(
                "unsafe shard path `{shard}` in {}",
                index_path.display()
            ));
        }
    }
    Ok((index, shards))
}

/// Load all shards named by a Hugging Face `*.safetensors.index.json` file.
/// Each indexed tensor is checked against the shard in which it was found.
pub fn load_native_sharded(
    index_path: &Path,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    let (index, shards) = read_index(index_path)?;
    let parent = index_path.parent().unwrap_or_else(|| Path::new("."));
    let mut tensors = HashMap::with_capacity(index.weight_map.len());
    let mut metadata = HashMap::new();

    for shard in shards {
        let (shard_tensors, shard_metadata) = load_native(&parent.join(&shard))?;
        metadata.extend(shard_metadata);
        for (name, tensor) in shard_tensors {
            let Some(expected_shard) = index.weight_map.get(&name) else {
                continue;
            };
            if expected_shard != &shard {
                return Err(format!(
                    "tensor `{name}` was found in `{shard}`, index assigns it to `{expected_shard}`"
                ));
            }
            if tensors.insert(name.clone(), tensor).is_some() {
                return Err(format!("duplicate indexed tensor `{name}`"));
            }
        }
    }
    let missing = index
        .weight_map
        .keys()
        .filter(|name| !tensors.contains_key(*name))
        .take(8)
        .cloned()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!(
            "SafeTensors shards are missing indexed tensors: {}",
            missing.join(", ")
        ));
    }
    Ok((tensors, metadata))
}

/// One shard's open file; tensor bytes are read on demand.
struct ReaderShard {
    file: File,
}

/// A tensor's header entry, resolved to an absolute range in its shard.
struct ReaderEntry {
    shard: usize,
    abs_start: usize,
    len: usize,
    dtype: DType,
    shape: Vec<usize>,
}

/// A checkpoint read one tensor at a time.
///
/// `open` reads only headers; `take` reads the named tensor's bytes with
/// `read_exact_at`, so a caller that consumes tensors as it builds device state
/// never materialises the whole checkpoint. This is the streaming counterpart
/// of [`load_native_path`], and it preserves the same sharded-index validation,
/// duplicate/missing checks, unsafe-path rejection and metadata union.
///
/// `take` uses `std::os::unix::fs::FileExt::read_exact_at`, so streaming
/// requires a Unix target.
pub struct CheckpointReader {
    shards: Vec<ReaderShard>,
    entries: HashMap<String, ReaderEntry>,
    metadata: HashMap<String, String>,
    files: Vec<PathBuf>,
}

impl CheckpointReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        let resolved = resolve_checkpoint(path)?;
        let mut reader = Self {
            shards: Vec::new(),
            entries: HashMap::new(),
            metadata: HashMap::new(),
            files: Vec::new(),
        };
        if is_index(&resolved) {
            let (index, shards) = read_index(&resolved)?;
            let parent = resolved.parent().unwrap_or_else(|| Path::new("."));
            for shard_name in shards {
                let shard_path = parent.join(&shard_name);
                let (file, header) = parse_shard_header(&shard_path)?;
                let shard_index = reader.shards.len();
                reader.shards.push(ReaderShard { file });
                reader.files.push(shard_path);
                reader.metadata.extend(header.metadata);
                for (name, range) in header.entries {
                    let Some(expected) = index.weight_map.get(&name) else {
                        continue;
                    };
                    if expected != &shard_name {
                        return Err(format!(
                            "tensor `{name}` was found in `{shard_name}`, index assigns it to `{expected}`"
                        ));
                    }
                    if reader
                        .entries
                        .insert(
                            name.clone(),
                            ReaderEntry {
                                shard: shard_index,
                                abs_start: range.abs_start,
                                len: range.len,
                                dtype: range.dtype,
                                shape: range.shape,
                            },
                        )
                        .is_some()
                    {
                        return Err(format!("duplicate indexed tensor `{name}`"));
                    }
                }
            }
            let missing = index
                .weight_map
                .keys()
                .filter(|name| !reader.entries.contains_key(*name))
                .take(8)
                .cloned()
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                return Err(format!(
                    "SafeTensors shards are missing indexed tensors: {}",
                    missing.join(", ")
                ));
            }
        } else {
            let (file, header) = parse_shard_header(&resolved)?;
            reader.shards.push(ReaderShard { file });
            reader.files.push(resolved.clone());
            reader.metadata.extend(header.metadata);
            for (name, range) in header.entries {
                reader.entries.insert(
                    name,
                    ReaderEntry {
                        shard: 0,
                        abs_start: range.abs_start,
                        len: range.len,
                        dtype: range.dtype,
                        shape: range.shape,
                    },
                );
            }
        }
        Ok(reader)
    }

    /// Tensor names in the header, excluding `__metadata__` and consumed keys.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    pub fn files(&self) -> &[PathBuf] {
        &self.files
    }

    /// Advise Linux that an uploaded checkpoint no longer needs its disk cache.
    /// Unified-memory drivers can require free pages to reserve a large GPU arena.
    pub fn release_page_cache(&self) {
        #[cfg(target_os = "linux")]
        for shard in &self.shards {
            use std::os::fd::AsRawFd;
            // SAFETY: this reader owns the open descriptor. The kernel advice
            // covers the whole file and leaves its contents and offset intact.
            unsafe { libc::posix_fadvise(shard.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }

    /// Read one tensor, removing it from the reader. `Ok(None)` when the name is
    /// absent or was already taken, matching a map's `remove` semantics.
    pub fn take(&mut self, name: &str) -> Result<Option<Tensor>, String> {
        use std::os::unix::fs::FileExt;

        let Some(entry) = self.entries.remove(name) else {
            return Ok(None);
        };
        let mut bytes = vec![0u8; entry.len];
        self.shards[entry.shard]
            .file
            .read_exact_at(&mut bytes, entry.abs_start as u64)
            .map_err(|e| format!("failed to read tensor '{name}': {e}"))?;
        let tensor = Tensor::from_raw(Shape::from(entry.shape), entry.dtype, Device::Cpu, bytes)
            .map_err(|e| format!("tensor '{name}' construction error: {e}"))?;
        Ok(Some(tensor))
    }

}

/// One tensor's validated absolute range in its shard.
struct TensorRange {
    dtype: DType,
    shape: Vec<usize>,
    abs_start: usize,
    len: usize,
}

/// One shard's parsed header: tensor ranges and the `__metadata__` entries.
struct ShardHeader {
    entries: Vec<(String, TensorRange)>,
    metadata: HashMap<String, String>,
}

/// Open one shard, parse its header and validate every entry's file range.
///
/// `CheckpointReader::open` and `load_impl` both call this, so a streaming
/// reader and a whole-file load produce the same error for the same malformed
/// header. The returned file is read with absolute offsets by the caller.
fn parse_shard_header(path: &Path) -> Result<(File, ShardHeader), String> {
    use std::os::unix::fs::FileExt;

    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let file_len = usize::try_from(
        file.metadata()
            .map_err(|e| format!("failed to stat {}: {e}", path.display()))?
            .len(),
    )
    .map_err(|_| "SafeTensors file is larger than this platform's address space".to_string())?;
    if file_len < 8 {
        return Err("file too small to be a SafeTensors file".into());
    }

    let mut length_bytes = [0u8; 8];
    file.read_exact_at(&mut length_bytes, 0)
        .map_err(|e| format!("failed to read header length: {e}"))?;
    let header_len = u64::from_le_bytes(length_bytes);
    let data_start_u64 = 8u64
        .checked_add(header_len)
        .ok_or_else(|| format!("header length {header_len} overflows the file offset range"))?;
    if (file_len as u64) < data_start_u64 {
        return Err(format!(
            "file too small: expected at least {} bytes, got {}",
            data_start_u64, file_len
        ));
    }
    let data_start = usize::try_from(data_start_u64)
        .map_err(|_| format!("header length {header_len} is too large for this platform"))?;
    let header_len = usize::try_from(header_len)
        .map_err(|_| format!("header length {header_len} is too large for this platform"))?;

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact_at(&mut header_bytes, 8)
        .map_err(|e| format!("failed to read header: {e}"))?;
    let header_json = std::str::from_utf8(&header_bytes)
        .map_err(|e| format!("invalid UTF-8 in header: {e}"))?;
    let raw: HashMap<String, serde_json::Value> =
        serde_json::from_str(header_json).map_err(|e| format!("JSON parse error: {e}"))?;

    let mut metadata = HashMap::new();
    if let Some(serde_json::Value::Object(meta)) = raw.get("__metadata__") {
        for (key, value) in meta {
            if let Some(text) = value.as_str() {
                metadata.insert(key.clone(), text.to_string());
            }
        }
    }

    let mut entries = Vec::new();
    for (name, value) in &raw {
        if name == "__metadata__" {
            continue;
        }
        let info: TensorInfo = serde_json::from_value(value.clone())
            .map_err(|e| format!("failed to parse tensor '{name}': {e}"))?;
        let dtype = parse_dtype(&info.dtype)
            .ok_or_else(|| format!("unsupported dtype '{}' for tensor '{name}'", info.dtype))?;
        let [start, end] = info.data_offsets;
        if start > end {
            return Err(format!(
                "tensor '{name}': data_offsets [{start}, {end}] start exceeds end"
            ));
        }
        let abs_start = data_start.checked_add(start).ok_or_else(|| {
            format!("tensor '{name}': data_offsets [{start}, {end}] overflow the file offset range")
        })?;
        let abs_end = data_start.checked_add(end).ok_or_else(|| {
            format!("tensor '{name}': data_offsets [{start}, {end}] overflow the file offset range")
        })?;
        if abs_end > file_len {
            return Err(format!(
                "tensor '{name}': data_offsets [{start}, {end}] exceed file size {file_len}"
            ));
        }
        // SafeTensors packs the data buffer densely: one entry's byte range is
        // exactly the dtype extent times the element count. Check it here,
        // before any byte is read, so the whole-file and streaming readers
        // reject a truncated or padded range with the same error. Fold with
        // checked arithmetic; `Shape::numel()` uses `product()`, which wraps in
        // release builds.
        let expected = info
            .shape
            .iter()
            .try_fold(dtype.size_in_bytes(), |bytes, dimension| {
                bytes.checked_mul(*dimension)
            })
            .ok_or_else(|| {
                format!(
                    "tensor '{name}': shape {:?} overflows its byte size",
                    info.shape
                )
            })?;
        let len = abs_end - abs_start;
        if len != expected {
            return Err(format!(
                "tensor '{name}': data_offsets [{start}, {end}] span {len} bytes, but {} {:?} \
                 needs {expected} bytes",
                info.dtype, info.shape
            ));
        }
        entries.push((
            name.clone(),
            TensorRange {
                dtype,
                shape: info.shape,
                abs_start,
                len,
            },
        ));
    }
    Ok((file, ShardHeader { entries, metadata }))
}

fn load_impl(
    path: &Path,
    upcast_bf16: bool,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>), String> {
    use std::os::unix::fs::FileExt;

    // Read each tensor instead of mapping the file: a mapping keeps the whole
    // checkpoint resident while every tensor is copied to the heap, so the load
    // peaks at roughly twice the checkpoint size instead of once.
    let (file, ShardHeader { entries, metadata }) = parse_shard_header(path)?;
    let mut tensors = HashMap::new();

    for (name, range) in entries {
        let mut bytes = vec![0u8; range.len];
        file.read_exact_at(&mut bytes, range.abs_start as u64)
            .map_err(|e| format!("failed to read tensor '{name}': {e}"))?;
        let shape = Shape::from(range.shape);

        // BF16: upcast to F32 for the legacy path, or keep native for bf16 CUDA.
        let tensor = if range.dtype == DType::BF16 && upcast_bf16 {
            let bf16_bytes: &[u8] = &bytes;
            let bf16_data: &[half::bf16] = bytemuck::cast_slice(bf16_bytes);
            let f32_data: Vec<f32> = bf16_data.iter().map(|b| b.to_f32()).collect();
            Tensor::from_f32(shape.dims().to_vec(), &f32_data)
                .map_err(|e| format!("tensor '{name}' bf16->f32 conversion error: {e}"))?
        } else {
            Tensor::from_raw(shape, range.dtype, Device::Cpu, bytes)
                .map_err(|e| format!("tensor '{name}' construction error: {e}"))?
        };

        tensors.insert(name, tensor);
    }

    Ok((tensors, metadata))
}

/// Try to extract a ModelConfig from SafeTensors metadata.
/// Falls back to TinyLlama defaults for any missing fields.
pub fn config_from_metadata(metadata: &HashMap<String, String>) -> ModelConfig {
    // HuggingFace stores config as JSON in the __metadata__ section
    // Key: "config" (or individual keys like "hidden_size", etc.)
    // Try to parse a JSON config blob first
    if let Some(config_json) = metadata.get("config") {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(config_json) {
            return ModelConfig {
                hidden_size: v["hidden_size"].as_u64().unwrap_or(2048) as usize,
                intermediate_size: v["intermediate_size"].as_u64().unwrap_or(5632) as usize,
                n_layers: v["num_hidden_layers"].as_u64().unwrap_or(22) as usize,
                n_heads: v["num_attention_heads"].as_u64().unwrap_or(32) as usize,
                n_kv_heads: v["num_key_value_heads"].as_u64().unwrap_or(4) as usize,
                vocab_size: v["vocab_size"].as_u64().unwrap_or(32000) as usize,
                max_seq_len: v["max_position_embeddings"].as_u64().unwrap_or(2048) as usize,
                rope_theta: v["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
                rms_norm_eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            };
        }
    }
    // Fall back to per-key metadata (some exporters write individual keys)
    ModelConfig {
        hidden_size: parse_meta_usize(metadata, "hidden_size", 2048),
        intermediate_size: parse_meta_usize(metadata, "intermediate_size", 5632),
        n_layers: parse_meta_usize(metadata, "num_hidden_layers", 22),
        n_heads: parse_meta_usize(metadata, "num_attention_heads", 32),
        n_kv_heads: parse_meta_usize(metadata, "num_key_value_heads", 4),
        vocab_size: parse_meta_usize(metadata, "vocab_size", 32000),
        max_seq_len: parse_meta_usize(metadata, "max_position_embeddings", 2048),
        rope_theta: parse_meta_f32(metadata, "rope_theta", 10000.0),
        rms_norm_eps: parse_meta_f32(metadata, "rms_norm_eps", 1e-5),
    }
}

fn parse_meta_usize(m: &HashMap<String, String>, key: &str, default: usize) -> usize {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn parse_meta_f32(m: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn parse_dtype(s: &str) -> Option<DType> {
    match s {
        "F32" => Some(DType::F32),
        "F16" => Some(DType::F16),
        "BF16" => Some(DType::BF16),
        "F8_E4M3" => Some(DType::F8E4M3),
        // SafeTensors has no sub-byte float dtype, so quantizers that emit
        // packed FP4 store it as U8 with the trailing dimension halved.
        // `E2M1Pair` means exactly that -- one byte holding two E2M1 values --
        // so the mapping preserves both the byte layout and the element count.
        //
        // This assumes U8 tensors in a checkpoint are packed FP4. If a
        // checkpoint ever stores genuine byte data under U8, the mismatch
        // surfaces at the model layer as a dtype error rather than silently
        // producing wrong numbers, because every consumer of `E2M1Pair`
        // requires the NVFP4 quantization contract.
        "U8" => Some(DType::E2M1Pair),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// Build a minimal SafeTensors file in memory.
    fn make_safetensors(tensors: &[(&str, DType, &[usize], &[u8])]) -> Vec<u8> {
        make_safetensors_with_metadata(tensors, &[])
    }

    fn make_safetensors_with_metadata(
        tensors: &[(&str, DType, &[usize], &[u8])],
        metadata: &[(&str, &str)],
    ) -> Vec<u8> {
        // Build JSON header
        let mut data_offset = 0usize;
        let mut tensor_entries = Vec::new();

        for (name, dtype, shape, data) in tensors {
            let dtype_str = match dtype {
                DType::F32 => "F32",
                DType::F16 => "F16",
                DType::BF16 => "BF16",
                DType::F8E4M3 => "F8_E4M3",
                DType::E2M1Pair => "U8",
                #[allow(unreachable_patterns)]
                other => panic!("fixture does not support dtype {other}"),
            };
            let shape_json: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            let end = data_offset + data.len();
            tensor_entries.push(format!(
                r#""{name}": {{"dtype": "{dtype_str}", "shape": [{shape}], "data_offsets": [{start}, {end}]}}"#,
                shape = shape_json.join(", "),
                start = data_offset,
            ));
            data_offset = end;
        }

        if !metadata.is_empty() {
            let entries = metadata
                .iter()
                .map(|(key, value)| format!(r#""{key}": "{value}""#))
                .collect::<Vec<_>>();
            tensor_entries.push(format!(r#""__metadata__": {{{}}}"#, entries.join(", ")));
        }
        let header_json = format!("{{{}}}", tensor_entries.join(", "));
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u64;

        let mut out = Vec::new();
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        for (_, _, _, data) in tensors {
            out.extend_from_slice(data);
        }
        out
    }

    /// Build a file whose header is written verbatim, so a test can produce
    /// offsets that the normal fixture would never emit.
    fn make_safetensors_with_raw_header(header_json: &str, data: &[u8]) -> Vec<u8> {
        let mut out = (header_json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header_json.as_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn test_load_f32_tensor() {
        let data: Vec<u8> = vec![1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[("weight", DType::F32, &[2, 2], &data)]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (tensors, _) = load(tmp.path()).unwrap();
        assert!(tensors.contains_key("weight"));
        let t = &tensors["weight"];
        assert_eq!(t.shape().dims(), &[2, 2]);
        assert_eq!(t.dtype(), DType::F32);
        let got = t.as_f32().unwrap();
        assert_eq!(got, &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_load_multiple_tensors() {
        let a_data: Vec<u8> = vec![1.0f32, 2.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        let b_data: Vec<u8> = vec![10.0f32, 20.0, 30.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[
            ("a", DType::F32, &[2], &a_data),
            ("b", DType::F32, &[3], &b_data),
        ]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (tensors, _) = load(tmp.path()).unwrap();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors["a"].numel(), 2);
        assert_eq!(tensors["b"].numel(), 3);
    }

    #[test]
    fn test_load_bf16_tensor() {
        use half::bf16;
        let bf16_data: Vec<u8> = vec![bf16::from_f32(1.0), bf16::from_f32(2.0)]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[("w", DType::BF16, &[2], &bf16_data)]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (tensors, _) = load(tmp.path()).unwrap();
        // BF16 is converted to F32 during loading for compatibility
        assert_eq!(tensors["w"].dtype(), DType::F32);
        let data = tensors["w"].as_f32().unwrap();
        assert!((data[0] - 1.0).abs() < 1e-3);
        assert!((data[1] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn test_load_native_bf16_preserves_dtype() {
        use half::bf16;
        let bf16_data: Vec<u8> = vec![bf16::from_f32(1.5), bf16::from_f32(-2.25)]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let file_bytes = make_safetensors(&[("w", DType::BF16, &[2], &bf16_data)]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        // load_native keeps bf16 as bf16 — the on-disk dtype is preserved.
        let (tensors, _) = load_native(tmp.path()).unwrap();
        assert_eq!(tensors["w"].dtype(), DType::BF16);
        let data = tensors["w"].as_bf16().unwrap();
        assert!((data[0].to_f32() - 1.5).abs() < 1e-3);
        assert!((data[1].to_f32() - -2.25).abs() < 1e-3);
    }

    #[test]
    fn test_unsupported_dtype_skipped() {
        // Build a header with an INT8 tensor — should fail gracefully
        let header_json = r#"{"x": {"dtype": "I8", "shape": [4], "data_offsets": [0, 4]}}"#;
        let header_len = header_json.len() as u64;
        let mut file_bytes = header_len.to_le_bytes().to_vec();
        file_bytes.extend_from_slice(header_json.as_bytes());
        file_bytes.extend_from_slice(&[0u8; 4]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let result = load(tmp.path());
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("unsupported dtype"));
    }

    #[test]
    fn test_u8_loads_as_packed_fp4_preserving_bytes() {
        // A quantizer writes packed FP4 as U8 with the trailing dimension
        // halved: this [2, 3] U8 tensor encodes a [2, 6] FP4 operand.
        let packed: [u8; 6] = [0x21, 0x43, 0x65, 0x07, 0x12, 0x34];
        let file_bytes = make_safetensors(&[("w", DType::E2M1Pair, &[2, 3], &packed)]);
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (tensors, _) = load_native(tmp.path()).unwrap();
        let tensor = &tensors["w"];
        assert_eq!(tensor.dtype(), DType::E2M1Pair);
        // The shape stays physical; the caller derives logical K as 2 * 3.
        assert_eq!(tensor.shape().dims(), &[2, 3]);
        assert_eq!(tensor.as_e2m1_pairs().unwrap(), &packed);
    }

    #[test]
    fn test_load_native_sharded_index() {
        let directory = tempfile::tempdir().unwrap();
        let a_data = [half::f16::from_f32(1.5)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let b_data = [half::f16::from_f32(-2.0)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(
            directory.path().join("model-00001-of-00002.safetensors"),
            make_safetensors(&[("a", DType::F16, &[1], &a_data)]),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("model-00002-of-00002.safetensors"),
            make_safetensors(&[("b", DType::F16, &[1], &b_data)]),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let (tensors, _) = load_native_path(directory.path()).unwrap();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors["a"].dtype(), DType::F16);
        assert_eq!(tensors["b"].as_f16().unwrap()[0].to_f32(), -2.0);
        assert_eq!(
            safetensors_files(directory.path()).unwrap(),
            [
                directory.path().join("model-00001-of-00002.safetensors"),
                directory.path().join("model-00002-of-00002.safetensors"),
            ]
        );
    }

    #[test]
    fn test_safetensors_files_resolves_without_reading_tensors() {
        let directory = tempfile::tempdir().unwrap();
        let only = directory.path().join("weights.safetensors");
        std::fs::write(&only, b"not parsed").unwrap();
        assert_eq!(safetensors_files(directory.path()).unwrap(), [only.clone()]);
        assert_eq!(safetensors_files(&only).unwrap(), [only]);

        std::fs::write(directory.path().join("second.safetensors"), b"").unwrap();
        assert!(safetensors_files(directory.path())
            .unwrap_err()
            .contains("no model.safetensors.index.json"));

        for shard in ["../outside.safetensors", "/abs.safetensors"] {
            let index = directory.path().join("model.safetensors.index.json");
            std::fs::write(&index, format!(r#"{{"weight_map":{{"a":"{shard}"}}}}"#)).unwrap();
            assert!(safetensors_files(directory.path())
                .unwrap_err()
                .contains("unsafe shard path"));
            assert!(load_native_path(directory.path())
                .unwrap_err()
                .contains("unsafe shard path"));
        }
    }

    fn assert_same_bytes(left: &Tensor, right: &Tensor) {
        assert_eq!(left.dtype(), right.dtype());
        assert_eq!(left.shape().dims(), right.shape().dims());
        match left.dtype() {
            DType::F32 => assert_eq!(
                left.as_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                right.as_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            ),
            DType::BF16 => assert_eq!(
                left.as_bf16().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                right.as_bf16().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            ),
            DType::F16 => assert_eq!(
                left.as_f16().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                right.as_f16().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            ),
            other => panic!("fixture does not compare dtype {other}"),
        }
    }

    #[test]
    fn checkpoint_reader_matches_the_whole_file_load() {
        let f32_data = vec![1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|x: &f32| x.to_le_bytes())
            .collect::<Vec<_>>();
        let bf16_data = vec![half::bf16::from_f32(1.5), half::bf16::from_f32(-2.25)]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        let file_bytes = make_safetensors_with_metadata(
            &[
                ("weight", DType::F32, &[2, 2], &f32_data),
                ("scale", DType::BF16, &[2], &bf16_data),
            ],
            &[("format", "pt")],
        );
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&file_bytes).unwrap();

        let (expected, expected_metadata) = load_native_path(tmp.path()).unwrap();
        let mut reader = CheckpointReader::open(tmp.path()).unwrap();
        assert_eq!(reader.metadata(), &expected_metadata);
        assert_eq!(reader.files(), [tmp.path().to_path_buf()]);
        let mut keys = reader.keys().collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(keys, ["scale", "weight"]);

        for name in ["weight", "scale"] {
            assert!(reader.contains(name));
            let tensor = reader.take(name).unwrap().expect("tensor present");
            assert_same_bytes(&tensor, &expected[name]);
            assert!(!reader.contains(name), "{name} was consumed");
            assert!(reader.take(name).unwrap().is_none(), "{name} is take-once");
        }
    }

    #[test]
    fn checkpoint_reader_reads_a_sharded_index_one_tensor_at_a_time() {
        let directory = tempfile::tempdir().unwrap();
        let a_data = [half::f16::from_f32(1.5)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let b_data = [half::f16::from_f32(-2.0)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let first = directory.path().join("model-00001-of-00002.safetensors");
        let second = directory.path().join("model-00002-of-00002.safetensors");
        std::fs::write(
            &first,
            make_safetensors_with_metadata(&[("a", DType::F16, &[1], &a_data)], &[("shard", "1")]),
        )
        .unwrap();
        std::fs::write(
            &second,
            make_safetensors_with_metadata(&[("b", DType::F16, &[1], &b_data)], &[("shard", "2")]),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        // The reader resolves the directory, reports the shard files in index
        // order, unions their metadata, and yields bytes identical to a load
        // that materialises every shard.
        let (expected, expected_metadata) = load_native_path(directory.path()).unwrap();
        let mut reader = CheckpointReader::open(directory.path()).unwrap();
        assert_eq!(reader.files(), [first, second]);
        assert_eq!(reader.metadata(), &expected_metadata);
        let mut keys = reader.keys().collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(keys, ["a", "b"]);
        for name in ["a", "b"] {
            let tensor = reader.take(name).unwrap().expect("tensor present");
            assert_same_bytes(&tensor, &expected[name]);
        }
        assert!(reader.keys().next().is_none());
    }

    #[test]
    fn checkpoint_reader_rejects_a_tensor_in_the_wrong_shard() {
        let directory = tempfile::tempdir().unwrap();
        let data = [half::f16::from_f32(1.0)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(
            directory.path().join("one.safetensors"),
            make_safetensors(&[
                ("a", DType::F16, &[1], &data),
                ("c", DType::F16, &[1], &data),
            ]),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("two.safetensors"),
            make_safetensors(&[("b", DType::F16, &[1], &data)]),
        )
        .unwrap();
        // Both shards are indexed (so the reader opens both), but `a` lives in
        // the shard the index does not assign it to.
        std::fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"two.safetensors","b":"two.safetensors","c":"one.safetensors"}}"#,
        )
        .unwrap();
        let error = CheckpointReader::open(directory.path())
            .err()
            .expect("a tensor in the wrong shard must be rejected");
        assert!(error.contains("index assigns it to"), "{error}");
    }

    #[test]
    fn checkpoint_reader_reports_missing_indexed_tensors() {
        let directory = tempfile::tempdir().unwrap();
        let data = [half::f16::from_f32(1.0)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(
            directory.path().join("one.safetensors"),
            make_safetensors(&[("a", DType::F16, &[1], &data)]),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"one.safetensors","absent":"one.safetensors"}}"#,
        )
        .unwrap();
        let error = CheckpointReader::open(directory.path())
            .err()
            .expect("an index naming an absent tensor must be rejected");
        assert!(error.contains("missing indexed tensors"), "{error}");
        assert!(error.contains("absent"), "{error}");
    }

    #[test]
    fn checkpoint_reader_rejects_unsafe_shard_paths() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"../outside.safetensors"}}"#,
        )
        .unwrap();
        let error = CheckpointReader::open(directory.path())
            .err()
            .expect("an unsafe shard path must be rejected");
        assert!(error.contains("unsafe shard path"), "{error}");
    }

    #[test]
    fn checkpoint_reader_and_load_reject_reversed_data_offsets() {
        let bytes = make_safetensors_with_raw_header(
            r#"{"x": {"dtype": "F32", "shape": [1], "data_offsets": [4, 0]}}"#,
            &[0u8; 4],
        );
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();

        let load_error = load(tmp.path()).unwrap_err();
        assert!(load_error.contains("data_offsets [4, 0]"), "{load_error}");
        assert!(load_error.contains("start exceeds end"), "{load_error}");
        let reader_error = CheckpointReader::open(tmp.path())
            .err()
            .expect("a reversed range must be rejected");
        assert_eq!(reader_error, load_error);
    }

    #[test]
    fn checkpoint_reader_and_load_reject_a_range_that_is_not_the_dtype_extent() {
        for (header, body) in [
            // F32 [2] needs 8 bytes; this range is truncated.
            (
                r#"{"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}"#,
                vec![0u8; 4],
            ),
            // The same tensor with four bytes too many.
            (
                r#"{"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 12]}}"#,
                vec![0u8; 12],
            ),
        ] {
            let bytes = make_safetensors_with_raw_header(header, &body);
            let mut tmp = NamedTempFile::new().unwrap();
            tmp.write_all(&bytes).unwrap();

            let load_error = load(tmp.path()).unwrap_err();
            assert!(load_error.contains("needs 8 bytes"), "{load_error}");
            let reader_error = CheckpointReader::open(tmp.path())
                .err()
                .expect("a range that is not the dtype extent must be rejected");
            assert_eq!(reader_error, load_error);
        }
    }

    #[test]
    fn checkpoint_reader_and_load_reject_data_offsets_that_overflow() {
        let header = format!(
            r#"{{"x": {{"dtype": "F32", "shape": [1], "data_offsets": [1, {}]}}}}"#,
            usize::MAX
        );
        let bytes = make_safetensors_with_raw_header(&header, &[0u8; 4]);
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();

        let load_error = load(tmp.path()).unwrap_err();
        assert!(
            load_error.contains("overflow the file offset range"),
            "{load_error}"
        );
        let reader_error = CheckpointReader::open(tmp.path())
            .err()
            .expect("an overflowing range must be rejected");
        assert_eq!(reader_error, load_error);
    }

    #[test]
    fn checkpoint_reader_and_load_reject_an_overflowing_header_length() {
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&u64::MAX.to_le_bytes()).unwrap();

        let load_error = load(tmp.path()).unwrap_err();
        assert!(load_error.contains("header length"), "{load_error}");
        let reader_error = CheckpointReader::open(tmp.path())
            .err()
            .expect("an overflowing header length must be rejected");
        assert_eq!(reader_error, load_error);
    }
}
