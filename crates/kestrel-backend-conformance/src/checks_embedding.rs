// SPDX-License-Identifier: Apache-2.0

use crate::dtype::encode_u32;
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32, sync, upload_bytes,
};
use kestrel_backend::{Context, PreparedWeight, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_UINT32;
pub(super) struct EmbeddingCheck<'a> {
    pub(super) prepared: &'a PreparedWeight,
    pub(super) weight_values: &'a [f32],
    pub(super) vocab: usize,
    pub(super) hidden: usize,
}

pub(super) fn check_embedding(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    weight: EmbeddingCheck<'_>,
    tokens: &[u32],
    label: &str,
) -> Result<(), String> {
    let EmbeddingCheck {
        prepared,
        weight_values,
        vocab,
        hidden,
    } = weight;

    let token_buffer = upload_bytes(ctx, stream, &encode_u32(tokens))?;
    let out_shape = [tokens.len() as u64, hidden as u64];
    let out_buffer = allocate(ctx, allocation_bytes(&out_shape, dtype)?)?;
    {
        let token_view = dense_view(&token_buffer, KESTREL_DTYPE_UINT32, &[tokens.len() as u64])?;
        let out_view = dense_view(&out_buffer, dtype, &out_shape)?;
        ctx.embedding_lookup(
            stream,
            &kestrel_backend::EmbeddingArgs {
                weight: prepared,
                token_ids: token_view,
                out: out_view,
            },
        )
        .map_err(|error| format!("{label} embedding_lookup failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
    let mut expected = Vec::with_capacity(tokens.len() * hidden);
    for &token in tokens {
        let row = usize::try_from(token).map_err(|_| format!("{label} token exceeds usize"))?;
        if row >= vocab {
            return Err(format!("{label} token {row} >= vocab {vocab}"));
        }
        let start = row
            .checked_mul(hidden)
            .ok_or_else(|| format!("{label} token offset overflows"))?;
        let end = start
            .checked_add(hidden)
            .ok_or_else(|| format!("{label} token range overflows"))?;
        let row_values = weight_values
            .get(start..end)
            .ok_or_else(|| format!("{label} row {row} unavailable for vocab {vocab}"))?;
        expected.extend(row_values.iter().map(|&value| f64::from(value)));
    }
    compare_close(&actual, &expected, dtype, label)?;
    let token_pre = upload_bytes(ctx, stream, &encode_u32(tokens))?;
    let out_pre = allocate(ctx, allocation_bytes(&out_shape, dtype)?)?;
    {
        let token_view = dense_view(&token_pre, KESTREL_DTYPE_UINT32, &[tokens.len() as u64])?;
        let out_view = dense_view(&out_pre, dtype, &out_shape)?;
        ctx.embedding_lookup_prevalidated(
            stream,
            &kestrel_backend::EmbeddingArgs {
                weight: prepared,
                token_ids: token_view,
                out: out_view,
            },
        )
        .map_err(|error| format!("{label} embedding_lookup_prevalidated failed: {error}"))?;
    }
    sync(stream)?;
    let actual = download_f32(ctx, stream, &out_pre, dtype)?;
    compare_close(&actual, &expected, dtype, &format!("{label} prevalidated"))
}
