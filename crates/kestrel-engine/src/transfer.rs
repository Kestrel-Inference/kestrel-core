// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{BackendError, Buffer, Context, Stream};
use kestrel_weights::{convert_tensor_bytes, dtype_size_bytes};

use crate::batch::checked_u64;
use crate::types::EngineError;

#[derive(Clone, Copy)]
pub(crate) struct HiddenEndpoint<'a> {
    pub(crate) context: &'a Context,
    pub(crate) stream: &'a Stream,
    pub(crate) dtype: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct HiddenTransfer<'a> {
    pub(crate) from: HiddenEndpoint<'a>,
    pub(crate) to: HiddenEndpoint<'a>,
    pub(crate) hidden: &'a Buffer,
    pub(crate) rows: usize,
    pub(crate) hidden_size: usize,
}

pub(crate) fn transfer_hidden(transfer: &HiddenTransfer<'_>) -> Result<Buffer, EngineError> {
    let HiddenTransfer {
        from,
        to,
        hidden,
        rows,
        hidden_size,
    } = *transfer;
    let rows_u64 = checked_u64(rows, "hidden row count")?;
    let hidden_u64 = checked_u64(hidden_size, "hidden size")?;
    let from_elem = dtype_size_bytes(from.dtype).ok_or_else(|| {
        EngineError::Unsupported(format!(
            "stage compute dtype {} has no element size",
            from.dtype
        ))
    })?;
    let to_elem = dtype_size_bytes(to.dtype).ok_or_else(|| {
        EngineError::Unsupported(format!(
            "stage compute dtype {} has no element size",
            to.dtype
        ))
    })?;
    let from_elem_u64 = u64::try_from(from_elem)
        .map_err(|_| EngineError::InvalidArgument("element size exceeds u64".to_string()))?;
    let to_elem_u64 = u64::try_from(to_elem)
        .map_err(|_| EngineError::InvalidArgument("element size exceeds u64".to_string()))?;
    let elements = rows_u64.checked_mul(hidden_u64).ok_or_else(|| {
        EngineError::InvalidArgument("hidden element count overflows u64".to_string())
    })?;
    let src_bytes = elements.checked_mul(from_elem_u64).ok_or_else(|| {
        EngineError::InvalidArgument("hidden byte size overflows u64".to_string())
    })?;
    if hidden.len() != src_bytes {
        return Err(EngineError::Backend(format!(
            "stage hidden buffer has {} bytes, expected {src_bytes}",
            hidden.len()
        )));
    }
    let dst_bytes = elements.checked_mul(to_elem_u64).ok_or_else(|| {
        EngineError::InvalidArgument("hidden byte size overflows u64".to_string())
    })?;
    let dst_bytes_usize = usize::try_from(dst_bytes).map_err(|_| {
        EngineError::InvalidArgument("hidden byte size exceeds host usize".to_string())
    })?;
    let mut host = from
        .context
        .alloc_pinned_host(src_bytes)
        .map_err(backend_error)?;
    from.context
        .copy_d2h(from.stream, hidden, 0, host.as_mut_slice())
        .map_err(backend_error)?;
    let next_input = to.context.alloc_buffer(dst_bytes).map_err(backend_error)?;
    if from.dtype == to.dtype {
        to.context
            .copy_h2d(to.stream, host.as_slice(), &next_input, 0)
            .map_err(backend_error)?;
        return Ok(next_input);
    }
    let converted = convert_hidden_bytes(host.as_slice(), from.dtype, to.dtype, dst_bytes_usize)?;
    let mut next_host = to
        .context
        .alloc_pinned_host(dst_bytes)
        .map_err(backend_error)?;
    next_host.as_mut_slice().copy_from_slice(&converted);
    to.context
        .copy_h2d(to.stream, next_host.as_slice(), &next_input, 0)
        .map_err(backend_error)?;
    Ok(next_input)
}

pub(crate) fn convert_hidden_bytes(
    bytes: &[u8],
    from_dtype: u32,
    to_dtype: u32,
    expected_bytes: usize,
) -> Result<Vec<u8>, EngineError> {
    let converted = convert_tensor_bytes(bytes, from_dtype, to_dtype).map_err(|error| {
        EngineError::Backend(format!("hidden dtype conversion failed: {error}"))
    })?;
    if converted.len() != expected_bytes {
        return Err(EngineError::Backend(format!(
            "converted hidden has {} bytes, expected {expected_bytes}",
            converted.len()
        )));
    }
    Ok(converted)
}

fn backend_error(error: BackendError) -> EngineError {
    EngineError::Backend(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::convert_hidden_bytes;
    use crate::types::EngineError;
    use kestrel_backend_abi::{KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
    use kestrel_weights::{decode_to_f32, encode_f32_values};

    #[test]
    fn convert_hidden_bytes_round_trips_f16_and_f32() {
        let values = [1.5f32, -2.25, 0.0, 0.125];
        let f32_bytes = encode_f32_values(&values, KESTREL_DTYPE_F32).expect("encode f32");
        let f16_expected = encode_f32_values(&values, KESTREL_DTYPE_F16).expect("encode f16");
        let f16 = convert_hidden_bytes(
            &f32_bytes,
            KESTREL_DTYPE_F32,
            KESTREL_DTYPE_F16,
            f16_expected.len(),
        )
        .expect("convert f32 to f16");
        assert_eq!(f16, f16_expected);
        let back =
            convert_hidden_bytes(&f16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, f32_bytes.len())
                .expect("convert f16 to f32");
        let decoded = decode_to_f32(&back, KESTREL_DTYPE_F32).expect("decode f32");
        assert_eq!(decoded, values);
    }

    #[test]
    fn convert_hidden_bytes_rejects_mismatched_size_and_bad_inputs() {
        let bytes = encode_f32_values(&[1.0], KESTREL_DTYPE_F32).expect("encode f32");
        let error = convert_hidden_bytes(&bytes, KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, bytes.len())
            .expect_err("mismatched expected byte length must fail");
        assert!(matches!(error, EngineError::Backend(_)));
        assert!(convert_hidden_bytes(&[0u8; 3], KESTREL_DTYPE_F32, KESTREL_DTYPE_F32, 3).is_err());
        assert!(convert_hidden_bytes(&bytes, KESTREL_DTYPE_F32, 9999, bytes.len()).is_err());
    }
}
