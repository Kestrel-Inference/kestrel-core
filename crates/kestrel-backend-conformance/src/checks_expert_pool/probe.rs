// SPDX-License-Identifier: Apache-2.0

use crate::checks_expert_pool_util::{cached_with, prepare_dense, route_with};
use crate::dtype::encode_u32;
use crate::harness::{allocate, allocation_bytes, dense_view, is_unsupported_error, upload_bytes};
use kestrel_backend::{Context, ExpertPoolLayout, HostQuantKind, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};

pub(super) fn probe_optional_expert_pool_ops(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
) -> Result<bool, String> {
    let layout = ExpertPoolLayout {
        gate_up_rows: 2,
        gate_up_cols: 1,
        down_rows: 1,
        down_cols: 1,
        quant_kind: HostQuantKind::W8PerChannel,
    };
    let pool = match ctx.create_expert_pool(0, layout) {
        Ok(pool) => pool,
        Err(error) if is_unsupported_error(&error) => return Ok(false),
        Err(error) => {
            return Err(format!(
                "expert_pool probe expert_pool_create failed: {error}"
            ));
        }
    };
    let router = prepare_dense(ctx, dtype, 1, 1, &[1.0])?;
    let hidden_buffer = allocate(ctx, allocation_bytes(&[0, 1], dtype)?)?;
    let indices_buffer = allocate(ctx, allocation_bytes(&[0, 1], KESTREL_DTYPE_UINT32)?)?;
    let probs_buffer = allocate(ctx, allocation_bytes(&[0, 1], KESTREL_DTYPE_F32)?)?;
    match route_with(
        ctx,
        stream,
        dense_view(&hidden_buffer, dtype, &[0, 1])?,
        &router,
        dense_view(&indices_buffer, KESTREL_DTYPE_UINT32, &[0, 1])?,
        dense_view(&probs_buffer, KESTREL_DTYPE_F32, &[0, 1])?,
        1,
        1,
        1,
        false,
    ) {
        Ok(()) => {}
        Err(error) if is_unsupported_error(&error) => return Ok(false),
        Err(error) => return Err(format!("expert_pool probe moe_route failed: {error}")),
    }
    let out_buffer = allocate(ctx, allocation_bytes(&[0, 1], dtype)?)?;
    let slots_buffer = upload_bytes(ctx, stream, &encode_u32(&[u32::MAX]))?;
    match cached_with(
        ctx,
        stream,
        dense_view(&hidden_buffer, dtype, &[0, 1])?,
        dense_view(&out_buffer, dtype, &[0, 1])?,
        dense_view(&indices_buffer, KESTREL_DTYPE_UINT32, &[0, 1])?,
        dense_view(&probs_buffer, KESTREL_DTYPE_F32, &[0, 1])?,
        dense_view(&slots_buffer, KESTREL_DTYPE_UINT32, &[1])?,
        &pool,
        None,
        None,
        None,
        1,
        1,
        1,
        1,
        1,
    ) {
        Ok(()) => {}
        Err(error) if is_unsupported_error(&error) => return Ok(false),
        Err(error) => {
            return Err(format!(
                "expert_pool probe moe_forward_cached failed: {error}"
            ));
        }
    }
    Ok(true)
}
