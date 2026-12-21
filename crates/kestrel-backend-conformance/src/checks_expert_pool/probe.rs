// SPDX-License-Identifier: Apache-2.0

use crate::checks_expert_pool_util::prepare_dense;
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
    match ctx.moe_route(
        stream,
        &kestrel_backend::MoeRouteArgs {
            hidden: dense_view(&hidden_buffer, dtype, &[0, 1])?,
            router_weight: &router,
            selected_idx: dense_view(&indices_buffer, KESTREL_DTYPE_UINT32, &[0, 1])?,
            selected_prob: dense_view(&probs_buffer, KESTREL_DTYPE_F32, &[0, 1])?,
            num_experts: 1,
            top_k: 1,
            hidden_size: 1,
            norm_topk_prob: false,
        },
    ) {
        Ok(()) => {}
        Err(error) if is_unsupported_error(&error) => return Ok(false),
        Err(error) => return Err(format!("expert_pool probe moe_route failed: {error}")),
    }
    let out_buffer = allocate(ctx, allocation_bytes(&[0, 1], dtype)?)?;
    let slots_buffer = upload_bytes(ctx, stream, &encode_u32(&[u32::MAX]))?;
    match ctx.moe_forward_cached(
        stream,
        &kestrel_backend::MoeForwardCachedArgs {
            hidden: dense_view(&hidden_buffer, dtype, &[0, 1])?,
            out: dense_view(&out_buffer, dtype, &[0, 1])?,
            selected_idx: dense_view(&indices_buffer, KESTREL_DTYPE_UINT32, &[0, 1])?,
            selected_prob: dense_view(&probs_buffer, KESTREL_DTYPE_F32, &[0, 1])?,
            expert_slots: dense_view(&slots_buffer, KESTREL_DTYPE_UINT32, &[1])?,
            pool: &pool,
            shared_gate_up: None,
            shared_down: None,
            shared_gate_weight: None,
            num_experts: 1,
            top_k: 1,
            moe_intermediate_size: 1,
            shared_intermediate_size: 1,
            hidden_size: 1,
        },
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
