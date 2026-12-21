// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Context, HostQuantKind, PreparedWeight};

use crate::harness::prepare_host_weight;

pub(crate) fn abi_quant_kind(kind: HostQuantKind) -> u32 {
    kind.abi_quant_kind()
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

use crate::dtype::encode_u32;
use crate::golden_expert_pool::{SharedGolden, dense_values, moe_forward_cached_golden};
use crate::harness::{
    allocate, allocation_bytes, compare_close, dense_view, download_f32, fixture_dim, sync,
    upload_bytes, upload_f32,
};
use kestrel_backend::{ExpertPool, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};
pub(crate) struct NativePoolCase<'a> {
    pub(crate) label: &'a str,
    pub(crate) pool: &'a ExpertPool,
    pub(crate) width: usize,
    pub(crate) seed: usize,
    pub(crate) slots: [(&'a [f32], &'a [f32]); 2],
    pub(crate) shared: SharedGolden<'a>,
    pub(crate) weights: [&'a PreparedWeight; 3],
}

pub(crate) fn check_native_pool(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    case: NativePoolCase<'_>,
) -> Result<(), String> {
    let NativePoolCase {
        label,
        pool,
        width: hidden,
        seed,
        slots,
        shared,
        weights: [shared_up_weight, shared_down_weight, shared_gate_weight],
    } = case;
    let intermediate = hidden;
    let shared_intermediate = hidden;
    let tokens = 2;
    let top_k = 1;
    let experts = 2;
    let hidden_values = dense_values(tokens, hidden, seed + 7);
    let hidden_buffer = upload_f32(ctx, stream, &hidden_values, dtype)?;
    let idx_values = [0u32, 1u32];
    let prob_values = [0.5f32, 0.75f32];
    let slot_values = [0u32, 1u32];
    let idx_buffer = upload_bytes(ctx, stream, &encode_u32(&idx_values))?;
    let prob_buffer = upload_f32(ctx, stream, &prob_values, KESTREL_DTYPE_F32)?;
    let slots_buffer = upload_bytes(ctx, stream, &encode_u32(&slot_values))?;
    let slot_refs = slots.map(Some);
    for shared_mode in [0u8, 2u8] {
        let label = format!("{label} cached shared {shared_mode}");
        let out_buffer = allocate(
            ctx,
            allocation_bytes(&[tokens as u64, hidden as u64], dtype)?,
        )?;
        let (up, down_w, gate_w) = if shared_mode > 0 {
            (
                Some(shared_up_weight),
                Some(shared_down_weight),
                Some(shared_gate_weight),
            )
        } else {
            (None, None, None)
        };
        ctx.moe_forward_cached(
            stream,
            &kestrel_backend::MoeForwardCachedArgs {
                hidden: dense_view(&hidden_buffer, dtype, &[tokens as u64, hidden as u64])?,
                out: dense_view(&out_buffer, dtype, &[tokens as u64, hidden as u64])?,
                selected_idx: dense_view(
                    &idx_buffer,
                    KESTREL_DTYPE_UINT32,
                    &[tokens as u64, top_k as u64],
                )?,
                selected_prob: dense_view(
                    &prob_buffer,
                    KESTREL_DTYPE_F32,
                    &[tokens as u64, top_k as u64],
                )?,
                expert_slots: dense_view(&slots_buffer, KESTREL_DTYPE_UINT32, &[experts as u64])?,
                pool,
                shared_gate_up: up,
                shared_down: down_w,
                shared_gate_weight: gate_w,
                num_experts: fixture_dim(experts),
                top_k: fixture_dim(top_k),
                moe_intermediate_size: fixture_dim(intermediate),
                shared_intermediate_size: if shared_mode > 0 {
                    fixture_dim(shared_intermediate)
                } else {
                    0
                },
                hidden_size: fixture_dim(hidden),
            },
        )
        .map_err(|error| format!("{label} forward failed: {error}"))?;
        sync(stream)?;
        let actual = download_f32(ctx, stream, &out_buffer, dtype)?;
        let shared_golden = (shared_mode > 0).then_some(&shared);
        let expected = moe_forward_cached_golden(
            &hidden_values,
            tokens,
            hidden,
            crate::golden_expert_pool::CachedExperts {
                intermediate,
                slots: &slot_refs,
                shared: shared_golden,
            },
            crate::golden_expert_pool::CachedRouting {
                selected_idx: &idx_values,
                selected_prob: &prob_values,
                expert_slots: &slot_values,
                top_k,
            },
        )?;
        compare_close(&actual, &expected, dtype, &label)?;
    }
    Ok(())
}
