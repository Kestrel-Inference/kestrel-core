// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::KESTREL_DTYPE_F16;

use super::super::{
    DeviceCandidate, PlanError, PlanModel, PlanRequest, kv_bytes_per_token, kv_layers_in_range,
    plan_execution_with_fixed_overhead,
};
use super::{all_float_caps, candidate, caps_with_dtypes, expect_err, expect_ok, model, request};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const ONE_MILLION_CONTEXT: usize = 1_048_576;

fn memory_request_with_model(model: PlanModel) -> PlanRequest {
    PlanRequest {
        model,
        pipeline_stages: 1,
        block_size: 16,
        max_context: 16,
        max_sequences: 1,
        preferred_dtype: None,
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    }
}

fn hybrid_qwen4_model() -> PlanModel {
    PlanModel {
        num_layers: 40,
        num_kv_layers: 10,
        num_kv_heads: 2,
        head_dim: 64,
        weight_bytes: 0,
    }
}

fn qwen4_35b_like_model(weight_bytes: u64) -> PlanModel {
    PlanModel {
        num_layers: 40,
        num_kv_layers: 10,
        num_kv_heads: 2,
        head_dim: 256,
        weight_bytes,
    }
}

fn one_million_context_request(model: PlanModel, kv_cache_resident: bool) -> PlanRequest {
    PlanRequest {
        model,
        pipeline_stages: 1,
        block_size: 16,
        max_context: ONE_MILLION_CONTEXT,
        max_sequences: 1,
        preferred_dtype: Some(KESTREL_DTYPE_F16),
        kv_blocks_per_stage: None,
        kv_cache_resident,
    }
}

fn f16_vram_candidate(vram_bytes: u64) -> DeviceCandidate {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = vram_bytes;
    candidate("plug-a", 0, caps)
}

#[test]
fn validation_rejects_more_kv_layers_than_total_layers() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mut model = model();
    model.num_kv_layers = model.num_layers + 1;
    let req = request(model, 1);

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InvalidArgument(_)));
}

#[test]
fn kv_bytes_per_token_uses_kv_layer_count_not_total_layers() {
    let full = PlanModel {
        num_layers: 40,
        num_kv_layers: 40,
        num_kv_heads: 2,
        head_dim: 64,
        weight_bytes: 0,
    };
    let hybrid = PlanModel {
        num_kv_layers: 10,
        ..full.clone()
    };
    let full_kv_layers = kv_layers_in_range(&full, 0, full.num_layers).expect("full KV layers");
    let hybrid_kv_layers =
        kv_layers_in_range(&hybrid, 0, hybrid.num_layers).expect("hybrid KV layers");
    let full_bytes = kv_bytes_per_token(full_kv_layers, &full, KESTREL_DTYPE_F16).expect("full kv");
    let hybrid_bytes =
        kv_bytes_per_token(hybrid_kv_layers, &hybrid, KESTREL_DTYPE_F16).expect("hybrid kv");
    assert_eq!(full_bytes, 40 * 2 * 2 * 64 * 2);
    assert_eq!(hybrid_bytes, 10 * 2 * 2 * 64 * 2);
    assert_eq!(hybrid_bytes * 4, full_bytes);

    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 100_000_000;
    let devices = vec![candidate("plug-a", 0, caps)];
    let full_plan = expect_ok(&devices, &memory_request_with_model(full));
    let hybrid_plan = expect_ok(&devices, &memory_request_with_model(hybrid));
    let usable = 100_000_000u64 * 9 / 10;
    assert_eq!(
        full_plan.stages[0].num_kv_blocks as u64,
        usable / (16 * 40 * 2 * 2 * 64 * 2)
    );
    assert_eq!(
        hybrid_plan.stages[0].num_kv_blocks as u64,
        usable / (16 * 10 * 2 * 2 * 64 * 2)
    );
    assert!(hybrid_plan.stages[0].num_kv_blocks > full_plan.stages[0].num_kv_blocks * 3);
}

#[test]
fn multi_stage_kv_layers_split_without_loss() {
    let full = hybrid_qwen4_model();
    let mut total = 0;
    for (start, end) in [(0, 13), (13, 27), (27, 40)] {
        let kv_layers = kv_layers_in_range(&full, start, end).expect("kv range");
        total += kv_layers;
    }
    assert_eq!(total, full.num_kv_layers);
    assert_eq!(kv_layers_in_range(&full, 0, 40).expect("all kv layers"), 10);
}

#[test]
fn multi_stage_kv_layers_follow_interleaved_layer_types() {
    let hybrid = hybrid_qwen4_model();
    let three_stage_boundaries = [0, 14, 27, 40];
    let three_stage_counts: Vec<usize> = three_stage_boundaries
        .windows(2)
        .map(|pair| kv_layers_in_range(&hybrid, pair[0], pair[1]).expect("kv range"))
        .collect();
    // Official Qwen4-35B full-attention layers are 0-based 3, 7, ..., 39.
    assert_eq!(three_stage_counts, vec![3, 3, 4]);
    assert_eq!(three_stage_counts.iter().sum::<usize>(), 10);

    let four_stage_counts: Vec<usize> = [0, 10, 20, 30, 40]
        .windows(2)
        .map(|pair| kv_layers_in_range(&hybrid, pair[0], pair[1]).expect("kv range"))
        .collect();
    assert_eq!(four_stage_counts, vec![2, 3, 2, 3]);

    let dense = PlanModel {
        num_kv_layers: 40,
        ..hybrid
    };
    let dense_counts: Vec<usize> = [0, 10, 20, 30, 40]
        .windows(2)
        .map(|pair| kv_layers_in_range(&dense, pair[0], pair[1]).expect("kv range"))
        .collect();
    assert_eq!(dense_counts, vec![10, 10, 10, 10]);
}

#[test]
fn qwen4_35b_like_1m_tiered_kv_uses_required_blocks_without_vram_charge() {
    let devices = vec![f16_vram_candidate(24 * GIB)];
    // 10 KV layers * 2 K/V * 2 heads * 256 dim * 2 bytes = 20 GiB at 1M.
    // With 2 GiB weights+fixed overhead resident KV cannot fit in 24 GiB
    // (21.6 GiB usable), but tiered KV only requires the weights to fit.
    let tiered = one_million_context_request(qwen4_35b_like_model(GIB), false);
    let plan = plan_execution_with_fixed_overhead(&devices, &tiered, GIB)
        .expect("tiered 1M plan should succeed on 24 GiB");
    assert_eq!(plan.stages[0].num_kv_blocks, 65_536);
    assert_eq!(plan.max_context, ONE_MILLION_CONTEXT);

    let mut resident = tiered.clone();
    resident.kv_cache_resident = true;
    let error = plan_execution_with_fixed_overhead(&devices, &resident, GIB)
        .expect_err("resident 20 GiB KV must not fit alongside 2 GiB on 24 GiB");
    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn tiered_kv_1m_block_count_is_independent_of_reported_vram() {
    for vram_gib in [4, 8, 24] {
        let devices = vec![f16_vram_candidate(vram_gib * GIB)];
        let request = one_million_context_request(qwen4_35b_like_model(0), false);
        let plan = plan_execution_with_fixed_overhead(&devices, &request, 512 * MIB)
            .expect("tiered plan should succeed when weights fit");
        assert_eq!(plan.stages[0].num_kv_blocks, 65_536);
    }
}

#[test]
fn explicit_block_count_never_bypasses_reported_memory_limits() {
    let devices = vec![f16_vram_candidate(8 * GIB)];
    let mut req = one_million_context_request(qwen4_35b_like_model(GIB), true);
    req.kv_blocks_per_stage = Some(65_536);
    assert!(matches!(
        expect_err(&devices, &req),
        PlanError::InsufficientMemory(_)
    ));
    req.kv_cache_resident = false;
    assert_eq!(expect_ok(&devices, &req).stages[0].num_kv_blocks, 65_536);
    req.model.weight_bytes = 8 * GIB;
    assert!(matches!(
        expect_err(&devices, &req),
        PlanError::InsufficientMemory(_)
    ));
}

#[test]
fn explicit_capacity_cannot_reserve_more_than_the_free_device_budget() {
    let mut device = f16_vram_candidate(24 * GIB);
    device.caps.vram_free_bytes = 8 * GIB;
    let mut req = one_million_context_request(qwen4_35b_like_model(GIB), true);
    req.max_context = 16;
    req.kv_blocks_per_stage = Some(65_536);
    assert!(matches!(
        expect_err(&[device.clone()], &req),
        PlanError::InsufficientMemory(_)
    ));
    req.kv_blocks_per_stage = Some(2);
    assert_eq!(expect_ok(&[device], &req).stages[0].num_kv_blocks, 2);
}

#[test]
fn tiered_kv_1m_plan_without_reported_vram_returns_required_blocks() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let request = one_million_context_request(qwen4_35b_like_model(0), false);
    let plan = plan_execution_with_fixed_overhead(&devices, &request, 0)
        .expect("tiered plan without VRAM report should succeed");
    assert_eq!(plan.stages[0].num_kv_blocks, 65_536);
}

#[test]
fn tiered_kv_1m_plan_still_fails_when_weights_exceed_usable_vram() {
    let devices = vec![f16_vram_candidate(4 * GIB)];
    let request = one_million_context_request(qwen4_35b_like_model(4 * GIB), false);
    let error = plan_execution_with_fixed_overhead(&devices, &request, 0)
        .expect_err("tiered KV must still reject weights that do not fit");
    assert!(matches!(error, PlanError::InsufficientMemory(_)));

    let request = one_million_context_request(qwen4_35b_like_model(GIB), false);
    let error = plan_execution_with_fixed_overhead(&devices, &request, 3 * GIB)
        .expect_err("tiered KV must reject weights plus fixed overhead that do not fit");
    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn qwen4_35b_like_1m_resident_kv_fails_on_4_gib_vram() {
    let devices = vec![f16_vram_candidate(4 * GIB)];
    let request = one_million_context_request(qwen4_35b_like_model(GIB), true);
    let error = plan_execution_with_fixed_overhead(&devices, &request, GIB)
        .expect_err("resident 20 GiB KV must fail on 4 GiB VRAM");
    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn dense_1m_resident_plan_is_unaffected() {
    let dense = PlanModel {
        num_kv_layers: 40,
        ..qwen4_35b_like_model(GIB)
    };
    let request = one_million_context_request(dense, true);
    let small = vec![f16_vram_candidate(24 * GIB)];
    let error = plan_execution_with_fixed_overhead(&small, &request, GIB)
        .expect_err("dense 1M resident KV must fail on 24 GiB");
    assert!(matches!(error, PlanError::InsufficientMemory(_)));

    let large = vec![f16_vram_candidate(100 * GIB)];
    let plan = plan_execution_with_fixed_overhead(&large, &request, GIB)
        .expect("dense 1M plan should still derive capacity from VRAM");
    let usable = 100 * GIB * 9 / 10;
    let kv_bytes_per_block = 16 * 40 * 2 * 2 * 256 * 2;
    assert_eq!(
        plan.stages[0].num_kv_blocks as u64,
        (usable - 2 * GIB) / kv_bytes_per_block
    );
}
