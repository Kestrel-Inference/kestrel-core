// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{KESTREL_ERR_UNSUPPORTED, KestrelStatus, fixed_str_bytes};

use crate::error::{BackendError, check_backend_status};

pub(crate) fn check_status(
    operation: &'static str,
    status: KestrelStatus,
) -> Result<(), BackendError> {
    check_backend_status(operation, status)
}

pub(crate) fn require_fn<T: Copy>(
    function: Option<T>,
    field: &'static str,
) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "backend vtable is missing required function pointer `{field}`"
        ))
    })
}

pub(crate) fn require_optional_fn<T: Copy>(
    function: Option<T>,
    operation: &'static str,
) -> Result<T, BackendError> {
    function.ok_or_else(|| BackendError::status(operation, KESTREL_ERR_UNSUPPORTED))
}

pub(crate) fn decode_fixed_utf8(buffer: &[u8], field: &str) -> Result<String, BackendError> {
    if !buffer.contains(&0) {
        return Err(BackendError::abi(format!("{field} is not NUL-terminated")));
    }
    let bytes = fixed_str_bytes(buffer);
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|error| BackendError::abi(format!("{field} is not valid UTF-8: {error}")))
}

pub(crate) fn decode_required_utf8(buffer: &[u8], field: &str) -> Result<String, BackendError> {
    let text = decode_fixed_utf8(buffer, field)?;
    if text.trim().is_empty() {
        return Err(BackendError::abi(format!("{field} must not be empty")));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{decode_fixed_utf8, decode_required_utf8};

    #[test]
    fn fixed_utf8_requires_nul_termination_and_valid_utf8() {
        assert_eq!(
            decode_fixed_utf8(b"cpu\0ignored", "vendor").expect("valid"),
            "cpu"
        );
        assert_eq!(decode_fixed_utf8(&[0u8; 4], "vendor").expect("empty"), "");
        let unterminated = decode_fixed_utf8(b"cpu", "vendor").expect_err("missing NUL");
        assert!(unterminated.to_string().contains("not NUL-terminated"));
        let invalid = decode_fixed_utf8(&[0xff, 0xfe, 0x00], "vendor").expect_err("bad UTF-8");
        assert!(invalid.to_string().contains("not valid UTF-8"));
    }

    #[test]
    fn required_utf8_rejects_empty_and_blank_strings() {
        assert_eq!(
            decode_required_utf8(b"kestrel\0", "name").expect("valid"),
            "kestrel"
        );
        for blank in [&b"\0"[..], b"  \0", b"\t\n\0"] {
            let error = decode_required_utf8(blank, "name").expect_err("blank");
            assert!(error.to_string().contains("must not be empty"));
        }
        let unterminated = decode_required_utf8(b"kestrel", "name").expect_err("missing NUL");
        assert!(unterminated.to_string().contains("not NUL-terminated"));
    }
}
