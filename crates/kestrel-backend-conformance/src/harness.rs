// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    BackendError, Buffer, Context, DeviceCaps, Plugin, PreparedWeight, Stream, TensorView,
    WeightView,
};
use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_ERR_ABORTED,
    KESTREL_ERR_CANCELLED, KESTREL_ERR_DEVICE, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG,
    KESTREL_ERR_NOT_FOUND, KESTREL_ERR_OUT_OF_MEMORY, KESTREL_ERR_UNSUPPORTED,
};

use crate::dtype::{decode_f32, dtype_label, elem_size, encode_f32};

pub(crate) const SKIP_PREFIX: &str = "skipped: ";

#[allow(
    clippy::expect_used,
    reason = "conformance fixture dimensions are fixed by the harness"
)]
pub(crate) fn fixture_dim(value: usize) -> u32 {
    u32::try_from(value).expect("conformance fixture dimension exceeds the v1 ABI")
}

#[allow(
    clippy::expect_used,
    reason = "the harness owns the fixed reference tensor shapes"
)]
pub(crate) fn fixture_len(value: u64) -> usize {
    usize::try_from(value).expect("conformance fixture exceeds host address space")
}

pub(crate) fn skipped_detail(detail: impl AsRef<str>) -> String {
    format!("{SKIP_PREFIX}{}", detail.as_ref())
}

pub(crate) fn is_unsupported_error(error: &BackendError) -> bool {
    matches!(
        error,
        BackendError::Status { code, .. } if *code == KESTREL_ERR_UNSUPPORTED
    )
}

const REPRESENTABLE: [f32; 15] = [
    -2.0, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0,
];

pub(crate) fn representable_values(seed: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|index| REPRESENTABLE[(index * 7 + seed) % REPRESENTABLE.len()])
        .collect()
}

pub(crate) fn supported_test_dtypes(caps: &DeviceCaps) -> Vec<u32> {
    [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16]
        .into_iter()
        .filter(|&dtype| caps.supports_dtype(dtype))
        .collect()
}

pub(crate) fn run_for_dtypes(
    dtypes: &[u32],
    mut check: impl FnMut(u32) -> Result<(), String>,
) -> Result<String, String> {
    if dtypes.is_empty() {
        return Err(String::from(
            "device 0 declares no supported test dtype among F32/F16/BF16",
        ));
    }
    for &dtype in dtypes {
        check(dtype).map_err(|detail| format!("dtype {}: {detail}", dtype_label(dtype)))?;
    }
    let names: Vec<&str> = dtypes.iter().map(|&dtype| dtype_label(dtype)).collect();
    Ok(format!("tested dtypes: [{}]", names.join(", ")))
}

pub(crate) fn open_session(plugin: &Plugin) -> Result<(Context, Stream), String> {
    let context = plugin
        .open_context(0)
        .map_err(|error| format!("open_context(0) failed: {error}"))?;
    let stream = context
        .create_stream()
        .map_err(|error| format!("create_stream failed: {error}"))?;
    Ok((context, stream))
}

pub(crate) fn sync(stream: &Stream) -> Result<(), String> {
    stream
        .sync()
        .map_err(|error| format!("stream sync failed: {error}"))
}

pub(crate) fn allocation_bytes(shape: &[u64], dtype: u32) -> Result<u64, String> {
    let numel = shape
        .iter()
        .try_fold(1u64, |accumulator, &dim| accumulator.checked_mul(dim));
    let numel = numel.ok_or_else(|| format!("shape {shape:?} element count overflows u64"))?;
    let element = elem_size(dtype)?;
    numel.checked_mul(element).ok_or_else(|| {
        format!("shape {shape:?} byte size overflows u64 for element size {element}")
    })
}

pub(crate) fn allocate(ctx: &Context, bytes: u64) -> Result<Buffer, String> {
    ctx.alloc_buffer(bytes)
        .map_err(|error| format!("alloc_buffer({bytes}) failed: {error}"))
}

pub(crate) fn dense_view<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
) -> Result<TensorView<'a>, String> {
    TensorView::dense(buffer, dtype, shape).map_err(|error| {
        format!(
            "TensorView::dense({} {shape:?}) failed: {error}",
            dtype_label(dtype)
        )
    })
}

pub(crate) fn upload_bytes(ctx: &Context, stream: &Stream, bytes: &[u8]) -> Result<Buffer, String> {
    let len = u64::try_from(bytes.len())
        .map_err(|_| format!("byte slice length {} exceeds u64", bytes.len()))?;
    let buffer = allocate(ctx, len)?;
    ctx.copy_h2d(stream, bytes, &buffer, 0)
        .map_err(|error| format!("copy_h2d({len} bytes) failed: {error}"))?;
    sync(stream)?;
    Ok(buffer)
}

pub(crate) fn upload_zero_bytes(
    ctx: &Context,
    stream: &Stream,
    bytes: usize,
) -> Result<Buffer, String> {
    upload_bytes(ctx, stream, &vec![0u8; bytes])
}

pub(crate) fn alternative_float_dtype(dtype: u32) -> Result<u32, String> {
    match dtype {
        KESTREL_DTYPE_F32 => Ok(KESTREL_DTYPE_F16),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(KESTREL_DTYPE_F32),
        other => Err(format!(
            "dtype {other} ({}) has no alternative float dtype",
            dtype_label(other)
        )),
    }
}

pub(crate) fn upload_f32(
    ctx: &Context,
    stream: &Stream,
    values: &[f32],
    dtype: u32,
) -> Result<Buffer, String> {
    let bytes = encode_f32(values, dtype)?;
    upload_bytes(ctx, stream, &bytes)
}

pub(crate) fn download_buffer(
    ctx: &Context,
    stream: &Stream,
    buffer: &Buffer,
) -> Result<Vec<u8>, String> {
    let len = usize::try_from(buffer.len())
        .map_err(|_| format!("buffer length {} exceeds usize", buffer.len()))?;
    let mut bytes = vec![0u8; len];
    ctx.copy_d2h(stream, buffer, 0, &mut bytes)
        .map_err(|error| format!("copy_d2h({len} bytes) failed: {error}"))?;
    sync(stream)?;
    Ok(bytes)
}

pub(crate) fn download_f32(
    ctx: &Context,
    stream: &Stream,
    buffer: &Buffer,
    dtype: u32,
) -> Result<Vec<f32>, String> {
    let bytes = download_buffer(ctx, stream, buffer)?;
    decode_f32(&bytes, dtype)
}

pub(crate) fn prepare_host_weight(
    ctx: &Context,
    dtype: u32,
    shape: &[u64],
    values: &[f32],
) -> Result<PreparedWeight, String> {
    let bytes = encode_f32(values, dtype)?;
    let view = WeightView::host(dtype, shape, &bytes).map_err(|error| {
        format!(
            "WeightView::host({} {shape:?}) failed: {error}",
            dtype_label(dtype)
        )
    })?;
    ctx.prepare_weight(&view).map_err(|error| {
        format!(
            "prepare_weight({} {shape:?}) failed: {error}",
            dtype_label(dtype)
        )
    })
}

pub(crate) fn check_bytes_equal(actual: &[u8], expected: &[u8], label: &str) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{label} length mismatch: actual {} vs expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (index, (actual_byte, expected_byte)) in actual.iter().zip(expected.iter()).enumerate() {
        if actual_byte != expected_byte {
            return Err(format!(
                "{label} mismatch at byte {index}: actual={actual_byte:#04x} expected={expected_byte:#04x}"
            ));
        }
    }
    Ok(())
}

pub(crate) fn check_u32_equal(actual: &[u32], expected: &[u32], label: &str) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{label} length mismatch: actual {} vs expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (index, (actual_value, expected_value)) in actual.iter().zip(expected.iter()).enumerate() {
        if actual_value != expected_value {
            return Err(format!(
                "{label} mismatch at index {index}: actual={actual_value} expected={expected_value}"
            ));
        }
    }
    Ok(())
}

fn dtype_tolerance(dtype: u32) -> Result<(f64, f64), String> {
    match dtype {
        KESTREL_DTYPE_F32 => Ok((2e-4, 2e-4)),
        KESTREL_DTYPE_F16 => Ok((2e-2, 2e-2)),
        KESTREL_DTYPE_BF16 => Ok((5e-2, 5e-2)),
        other => Err(format!(
            "no numeric tolerance defined for dtype {} ({other})",
            dtype_label(other)
        )),
    }
}

pub(crate) fn value_matches(actual: f32, expected: f64, atol: f64, rtol: f64) -> bool {
    if expected.is_nan() {
        return actual.is_nan();
    }
    if actual.is_nan() {
        return false;
    }
    if expected.is_infinite() || actual.is_infinite() {
        return actual.is_infinite()
            && expected.is_infinite()
            && actual.is_sign_positive() == expected.is_sign_positive();
    }
    ((actual as f64) - expected).abs() <= atol + rtol * expected.abs()
}

pub(crate) fn compare_values(
    actual: &[f32],
    expected: &[f64],
    atol: f64,
    rtol: f64,
    label: &str,
) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{label} length mismatch: actual {} vs expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (index, (actual_value, expected_value)) in actual.iter().zip(expected.iter()).enumerate() {
        if !value_matches(*actual_value, *expected_value, atol, rtol) {
            return Err(format!(
                "{label} mismatch at index {index}: actual={actual_value} expected={expected_value} (atol={atol}, rtol={rtol})"
            ));
        }
    }
    Ok(())
}

pub(crate) fn compare_close(
    actual: &[f32],
    expected: &[f64],
    dtype: u32,
    label: &str,
) -> Result<(), String> {
    let (atol, rtol) = dtype_tolerance(dtype)?;
    compare_values(actual, expected, atol, rtol, label)
}

pub(crate) fn check_f32_tolerance(
    actual: &[f32],
    expected: &[f64],
    atol: f64,
    rtol: f64,
    label: &str,
) -> Result<(), String> {
    compare_values(actual, expected, atol, rtol, label)
}

pub(crate) fn check_total_supported(dtypes: &[u32]) -> Result<u32, String> {
    dtypes
        .first()
        .copied()
        .ok_or_else(|| String::from("device 0 declares no supported test dtype among F32/F16/BF16"))
}

pub(crate) fn is_abi_error_code(code: u32) -> bool {
    matches!(
        code,
        KESTREL_ERR_INVALID_ARG
            | KESTREL_ERR_UNSUPPORTED
            | KESTREL_ERR_OUT_OF_MEMORY
            | KESTREL_ERR_DEVICE
            | KESTREL_ERR_CANCELLED
            | KESTREL_ERR_ABORTED
            | KESTREL_ERR_INTERNAL
            | KESTREL_ERR_NOT_FOUND
    )
}

pub(crate) fn status_name(code: u32) -> &'static str {
    match code {
        KESTREL_ERR_INVALID_ARG => "KESTREL_ERR_INVALID_ARG",
        KESTREL_ERR_UNSUPPORTED => "KESTREL_ERR_UNSUPPORTED",
        KESTREL_ERR_OUT_OF_MEMORY => "KESTREL_ERR_OUT_OF_MEMORY",
        KESTREL_ERR_DEVICE => "KESTREL_ERR_DEVICE",
        KESTREL_ERR_CANCELLED => "KESTREL_ERR_CANCELLED",
        KESTREL_ERR_ABORTED => "KESTREL_ERR_ABORTED",
        KESTREL_ERR_INTERNAL => "KESTREL_ERR_INTERNAL",
        KESTREL_ERR_NOT_FOUND => "KESTREL_ERR_NOT_FOUND",
        _ => "UNKNOWN",
    }
}

pub(crate) fn expect_abi_status<F>(label: &str, expected: u32, mut call: F) -> Result<(), String>
where
    F: FnMut() -> Result<(), BackendError>,
{
    for attempt in 0..2 {
        match call() {
            Err(BackendError::Status {
                code,
                name,
                operation,
            }) => {
                if !is_abi_error_code(code) {
                    return Err(format!(
                        "{label} attempt {}: plugin returned non-ABI error status code {code} ({name}) from {operation}",
                        attempt + 1
                    ));
                }
                if code != expected {
                    return Err(format!(
                        "{label} attempt {}: expected {expected} ({}), got {code} ({name}) from {operation}",
                        attempt + 1,
                        status_name(expected)
                    ));
                }
            }
            Err(other) => {
                return Err(format!(
                    "{label} attempt {}: expected ABI status {expected} ({}), got {other}",
                    attempt + 1,
                    status_name(expected)
                ));
            }
            Ok(()) => {
                return Err(format!(
                    "{label} attempt {}: expected ABI status {expected} ({}), but call succeeded",
                    attempt + 1,
                    status_name(expected)
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn expect_invalid_arg_status<F>(label: &str, call: F) -> Result<(), String>
where
    F: FnMut() -> Result<(), BackendError>,
{
    expect_abi_status(label, KESTREL_ERR_INVALID_ARG, call)
}

pub(crate) fn expect_unsupported_status<F>(label: &str, call: F) -> Result<(), String>
where
    F: FnMut() -> Result<(), BackendError>,
{
    expect_abi_status(label, KESTREL_ERR_UNSUPPORTED, call)
}

pub(crate) fn expect_invalid_or_unsupported_status<F>(
    label: &str,
    mut call: F,
) -> Result<(), String>
where
    F: FnMut() -> Result<(), BackendError>,
{
    for attempt in 0..2 {
        match call() {
            Err(BackendError::Status {
                code,
                name,
                operation,
            }) => {
                if !is_abi_error_code(code) {
                    return Err(format!(
                        "{label} attempt {}: plugin returned non-ABI error status code {code} ({name}) from {operation}",
                        attempt + 1
                    ));
                }
                if code != KESTREL_ERR_INVALID_ARG && code != KESTREL_ERR_UNSUPPORTED {
                    return Err(format!(
                        "{label} attempt {}: expected KESTREL_ERR_INVALID_ARG or KESTREL_ERR_UNSUPPORTED, got {code} ({name}) from {operation}",
                        attempt + 1
                    ));
                }
            }
            Err(other) => {
                return Err(format!(
                    "{label} attempt {}: expected ABI status INVALID_ARG or UNSUPPORTED, got {other}",
                    attempt + 1
                ));
            }
            Ok(()) => {
                return Err(format!(
                    "{label} attempt {}: expected ABI status INVALID_ARG or UNSUPPORTED, but call succeeded",
                    attempt + 1
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn expect_client_invalid_argument<T>(
    label: &str,
    result: Result<T, BackendError>,
) -> Result<(), String> {
    match result {
        Err(BackendError::InvalidArgument { .. }) => Ok(()),
        Err(other) => Err(format!(
            "{label}: expected BackendError::InvalidArgument, got {other}"
        )),
        Ok(_) => Err(format!(
            "{label}: expected BackendError::InvalidArgument, but call succeeded"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_backend_abi::KESTREL_DTYPE_UINT32;

    #[test]
    fn tolerance_matches_nan_and_mismatch_details() {
        assert!(value_matches(f32::NAN, f64::NAN, 1e-6, 1e-6));
        assert!(!value_matches(1.0, f64::NAN, 1e-6, 1e-6));
        assert!(value_matches(1.0 + 9e-5, 1.0, 2e-4, 2e-4));
        assert!(!value_matches(1.01, 1.0, 2e-4, 2e-4));
        let error = compare_close(&[0.0, 2.0], &[0.0, 1.0], KESTREL_DTYPE_F16, "op out")
            .expect_err("mismatch expected");
        assert!(error.contains("op out"), "{error}");
        assert!(error.contains("index 1"), "{error}");
        assert!(error.contains("actual=2"), "{error}");
        assert!(error.contains("expected=1"), "{error}");
    }

    #[test]
    fn allocation_bytes_and_dtype_list() {
        assert_eq!(allocation_bytes(&[0, 4], KESTREL_DTYPE_F16), Ok(0));
        assert_eq!(allocation_bytes(&[2, 3], KESTREL_DTYPE_F32), Ok(24));
        assert_eq!(allocation_bytes(&[3, 1], KESTREL_DTYPE_UINT32), Ok(12));
        assert!(allocation_bytes(&[u64::MAX, 2], KESTREL_DTYPE_F32).is_err());
        assert_eq!(
            run_for_dtypes(&[KESTREL_DTYPE_F32, KESTREL_DTYPE_BF16], |_| Ok(())),
            Ok(String::from("tested dtypes: [f32, bf16]"))
        );
        let error = run_for_dtypes(&[KESTREL_DTYPE_F16], |_| Err(String::from("bad")));
        assert_eq!(error, Err(String::from("dtype f16: bad")));
    }

    #[test]
    fn representable_values_stay_in_exact_set() {
        let values = representable_values(3, 40);
        assert_eq!(values.len(), 40);
        for value in values {
            assert!(REPRESENTABLE.contains(&value), "unexpected {value}");
        }
    }

    fn status_error(code: u32) -> BackendError {
        BackendError::Status {
            operation: "test_op",
            code,
            name: status_name(code),
        }
    }

    #[test]
    fn abi_error_codes_match_header_enum() {
        for code in 1..=8 {
            assert!(is_abi_error_code(code), "code {code}");
            assert_ne!(status_name(code), "UNKNOWN");
        }
        assert!(!is_abi_error_code(0));
        assert!(!is_abi_error_code(999));
        assert_eq!(status_name(999), "UNKNOWN");
    }

    #[test]
    fn expect_abi_status_accepts_deterministic_expected_code() {
        let mut calls = 0usize;
        expect_invalid_arg_status("invalid arg", || {
            calls += 1;
            Err(status_error(KESTREL_ERR_INVALID_ARG))
        })
        .expect("expected status");
        assert_eq!(calls, 2);
        expect_unsupported_status("unsupported", || Err(status_error(KESTREL_ERR_UNSUPPORTED)))
            .expect("expected unsupported");
    }

    #[test]
    fn expect_abi_status_rejects_wrong_non_abi_and_success_outcomes() {
        let error =
            expect_invalid_arg_status("wrong", || Err(status_error(KESTREL_ERR_UNSUPPORTED)))
                .expect_err("wrong code");
        assert!(error.contains("wrong"), "{error}");
        assert!(error.contains("KESTREL_ERR_INVALID_ARG"), "{error}");
        assert!(error.contains("KESTREL_ERR_UNSUPPORTED"), "{error}");

        let error = expect_invalid_arg_status("non-abi", || Err(status_error(1234)))
            .expect_err("non ABI code");
        assert!(error.contains("non-ABI error status code 1234"), "{error}");

        let error = expect_invalid_arg_status("client", || {
            Err(BackendError::InvalidArgument {
                message: String::from("client"),
            })
        })
        .expect_err("client error");
        assert!(error.contains("expected ABI status"), "{error}");

        let error = expect_invalid_arg_status("ok", || Ok(())).expect_err("unexpected success");
        assert!(error.contains("but call succeeded"), "{error}");
    }

    #[test]
    fn expect_invalid_or_unsupported_accepts_both_codes_only() {
        expect_invalid_or_unsupported_status("invalid", || {
            Err(status_error(KESTREL_ERR_INVALID_ARG))
        })
        .expect("invalid accepted");
        expect_invalid_or_unsupported_status("unsupported", || {
            Err(status_error(KESTREL_ERR_UNSUPPORTED))
        })
        .expect("unsupported accepted");
        let error = expect_invalid_or_unsupported_status("oom", || {
            Err(status_error(KESTREL_ERR_OUT_OF_MEMORY))
        })
        .expect_err("oom rejected");
        assert!(error.contains("KESTREL_ERR_INVALID_ARG"), "{error}");
        assert!(error.contains("KESTREL_ERR_OUT_OF_MEMORY"), "{error}");
        let error =
            expect_invalid_or_unsupported_status("ok", || Ok(())).expect_err("success rejected");
        assert!(error.contains("but call succeeded"), "{error}");
    }

    #[test]
    fn expect_client_invalid_argument_matches_only_client_error() {
        expect_client_invalid_argument(
            "client",
            Err::<(), _>(BackendError::InvalidArgument {
                message: String::from("bad argument"),
            }),
        )
        .expect("client invalid argument");
        let error = expect_client_invalid_argument(
            "status",
            Err::<(), _>(status_error(KESTREL_ERR_INVALID_ARG)),
        )
        .expect_err("status error");
        assert!(
            error.contains("expected BackendError::InvalidArgument"),
            "{error}"
        );
        let error = expect_client_invalid_argument("ok", Ok::<(), _>(())).expect_err("success");
        assert!(error.contains("but call succeeded"), "{error}");
    }
}
