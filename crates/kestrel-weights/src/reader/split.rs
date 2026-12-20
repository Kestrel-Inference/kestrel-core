// SPDX-License-Identifier: Apache-2.0

//! GGUF file discovery, including llama.cpp-style multi-part shards
//! (`<base>-00001-of-00002.gguf`, `<base>-00002-of-00002.gguf`, ...).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::{GGUF_MODEL_FILE_NAME, TensorEntry, invalid_format, io_error};
use crate::WeightError;

fn scan_gguf_files(directory: &Path) -> Result<Vec<PathBuf>, WeightError> {
    let directory_string = directory.display().to_string();
    let entries = fs::read_dir(directory).map_err(|error| io_error(&directory_string, &error))?;
    let mut candidates = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| io_error(&directory_string, &error))?;
        let path = entry.path();
        if !super::has_gguf_extension(&path) {
            continue;
        }
        let file_type = entry
            .file_type()
            .map_err(|error| io_error(&path.display().to_string(), &error))?;
        if file_type.is_file() {
            candidates.push(path);
        }
    }
    candidates.sort();
    Ok(candidates)
}

/// Returns `(prefix, shard_index, total_digits)` for a split GGUF file name.
fn split_spec(file_name: &str) -> Option<(&str, usize, &str)> {
    if file_name.len() < 5 || !file_name.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    let stem = &file_name[..file_name.len() - 5];
    let (left, total) = stem.rsplit_once("-of-")?;
    if total.is_empty() || !total.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let (prefix, index) = left.rsplit_once('-')?;
    if index.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let index = index.parse::<usize>().ok()?;
    Some((prefix, index, total))
}

fn resolve_split_group(
    files: &[PathBuf],
    prefix: &str,
    total_str: &str,
) -> Result<Option<Vec<PathBuf>>, WeightError> {
    let total = total_str.parse::<usize>().map_err(|_| {
        invalid_format(
            prefix,
            format!("invalid GGUF shard total in '{prefix}-*-of-{total_str}.gguf'"),
        )
    })?;
    if total < 2 {
        return Ok(None);
    }
    let mut shards: BTreeMap<usize, PathBuf> = BTreeMap::new();
    for path in files {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let Some((candidate_prefix, index, candidate_total)) = split_spec(name) else {
            continue;
        };
        if candidate_prefix == prefix
            && candidate_total == total_str
            && index >= 1
            && index <= total
        {
            shards.entry(index).or_insert_with(|| path.clone());
        }
    }
    if shards.is_empty() {
        return Ok(None);
    }
    let missing: Vec<String> = (1..=total)
        .filter(|index| !shards.contains_key(index))
        .map(|index| format!("{prefix}-{index:05}-of-{total_str}.gguf"))
        .collect();
    if !missing.is_empty() {
        return Err(invalid_format(
            prefix,
            format!(
                "incomplete split GGUF set; missing shards: {}",
                missing.join(", ")
            ),
        ));
    }
    Ok(Some(shards.into_values().collect()))
}

/// Finds the GGUF file(s) for a model directory: `model.gguf`, then a complete
/// split shard set, then the lexicographically first `.gguf` file.
pub(super) fn find_gguf_models(directory: &Path) -> Result<Option<Vec<PathBuf>>, WeightError> {
    let model_path = directory.join(GGUF_MODEL_FILE_NAME);
    match fs::metadata(&model_path) {
        Ok(metadata) if metadata.is_file() => return Ok(Some(vec![model_path])),
        Ok(_) => {
            return Err(invalid_format(
                &model_path.display().to_string(),
                "GGUF model path is not a regular file",
            ));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(io_error(&model_path.display().to_string(), &error)),
    }

    let candidates = scan_gguf_files(directory)?;
    for path in &candidates {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let Some((prefix, index, total_str)) = split_spec(name) else {
            continue;
        };
        if index == 1
            && let Some(group) = resolve_split_group(&candidates, prefix, total_str)?
        {
            return Ok(Some(group));
        }
    }
    Ok(candidates.into_iter().next().map(|path| vec![path]))
}

/// If `path` belongs to a split GGUF set, returns all sibling shards in order.
pub(super) fn split_group_for_path(path: &Path) -> Result<Option<Vec<PathBuf>>, WeightError> {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(None);
    };
    let Some((prefix, _, total_str)) = split_spec(name) else {
        return Ok(None);
    };
    let Some(parent) = path.parent() else {
        return Ok(None);
    };
    if total_str
        .parse::<usize>()
        .ok()
        .is_none_or(|total| total < 2)
    {
        return Ok(None);
    }
    let files = if parent.as_os_str().is_empty() {
        scan_gguf_files(Path::new("."))?
    } else {
        scan_gguf_files(parent)?
    };
    resolve_split_group(&files, prefix, total_str)
}

pub(super) fn parse_gguf_paths(
    paths: &[PathBuf],
) -> Result<BTreeMap<String, TensorEntry>, WeightError> {
    let mut tensors = BTreeMap::new();
    for path in paths {
        for (name, entry) in crate::gguf::parse_gguf(path)? {
            if tensors.insert(name.clone(), entry).is_some() {
                return Err(invalid_format(
                    &path.display().to_string(),
                    format!("duplicate tensor name '{name}' across GGUF shards"),
                ));
            }
        }
    }
    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use super::split_spec;

    #[test]
    fn parses_split_names() {
        assert_eq!(
            split_spec("model-00001-of-00002.gguf"),
            Some(("model", 1, "00002"))
        );
        assert_eq!(
            split_spec("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"),
            Some(("Qwen4-35B-A3B-UD-Q4_K_M", 2, "00002"))
        );
        assert_eq!(split_spec("model.gguf"), None);
        assert_eq!(split_spec("mmproj-F16.gguf"), None);
        assert_eq!(split_spec("bad-a-of-00002.gguf"), None);
    }
}
