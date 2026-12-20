// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    BackendError, Context, ExpertPool, HostQuantKind, MoeForwardCachedArgs, MoeRouteArgs,
    PreparedWeight, Stream, TensorView,
};

use crate::harness::prepare_host_weight;

pub(crate) fn abi_quant_kind(kind: HostQuantKind) -> u32 {
    kind.abi_quant_kind()
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
pub(crate) fn route_with(
    ctx: &Context,
    stream: &Stream,
    hidden: TensorView<'_>,
    router: &PreparedWeight,
    selected_idx: TensorView<'_>,
    selected_prob: TensorView<'_>,
    num_experts: u32,
    top_k: u32,
    hidden_size: u32,
    norm_topk_prob: bool,
) -> Result<(), BackendError> {
    ctx.moe_route(
        stream,
        &MoeRouteArgs {
            hidden,
            router_weight: router,
            selected_idx,
            selected_prob,
            num_experts,
            top_k,
            hidden_size,
            norm_topk_prob,
        },
    )
}

pub(crate) fn prepare_dense(
    ctx: &Context,
    dtype: u32,
    rows: usize,
    cols: usize,
    values: &[f32],
) -> Result<PreparedWeight, String> {
    prepare_host_weight(ctx, dtype, &[rows as u64, cols as u64], values)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
pub(crate) fn cached_with(
    ctx: &Context,
    stream: &Stream,
    hidden: TensorView<'_>,
    out: TensorView<'_>,
    selected_idx: TensorView<'_>,
    selected_prob: TensorView<'_>,
    expert_slots: TensorView<'_>,
    pool: &ExpertPool,
    shared_gate_up: Option<&PreparedWeight>,
    shared_down: Option<&PreparedWeight>,
    shared_gate_weight: Option<&PreparedWeight>,
    num_experts: u32,
    top_k: u32,
    moe_intermediate_size: u32,
    shared_intermediate_size: u32,
    hidden_size: u32,
) -> Result<(), BackendError> {
    ctx.moe_forward_cached(
        stream,
        &MoeForwardCachedArgs {
            hidden,
            out,
            selected_idx,
            selected_prob,
            expert_slots,
            pool,
            shared_gate_up,
            shared_down,
            shared_gate_weight,
            num_experts,
            top_k,
            moe_intermediate_size,
            shared_intermediate_size,
            hidden_size,
        },
    )
}
