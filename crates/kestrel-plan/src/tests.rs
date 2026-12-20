// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::DeviceCaps;
use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    KESTREL_DTYPE_UNKNOWN, dtype_bit,
};

use super::{
    DeviceCandidate, ExecutionPlan, PlanError, PlanModel, PlanRequest, StageDevice, plan_execution,
    plan_execution_with_fixed_overhead, select_compute_dtype,
};

const GIB: u64 = 1024 * 1024 * 1024;

fn caps_with_dtypes(dtypes: &[u32]) -> DeviceCaps {
    let dtype_mask = dtypes
        .iter()
        .fold(0u64, |mask, &dtype| mask | dtype_bit(dtype));
    DeviceCaps {
        vendor: "test-vendor".to_string(),
        device_name: "test-device".to_string(),
        arch: "test-arch".to_string(),
        compute_major: 0,
        compute_minor: 0,
        vram_total_bytes: 0,
        vram_free_bytes: 0,
        memory_bandwidth_bytes_per_sec: 0,
        compute_units: 0,
        max_shared_mem_per_block: 0,
        warp_size: 0,
        concurrency_flags: 0,
        dtype_mask,
        quant_mask: 0,
        feature_mask: 0,
        max_concurrency_hint: 0,
    }
}

fn candidate(plugin_id: &str, device_index: u32, caps: DeviceCaps) -> DeviceCandidate {
    DeviceCandidate {
        plugin_id: plugin_id.to_string(),
        device_index,
        caps,
    }
}

fn model() -> PlanModel {
    PlanModel {
        num_layers: 7,
        num_kv_layers: 7,
        num_kv_heads: 4,
        head_dim: 8,
        weight_bytes: 7 * GIB,
    }
}

fn request(model: PlanModel, pipeline_stages: usize) -> PlanRequest {
    PlanRequest {
        model,
        pipeline_stages,
        block_size: 16,
        max_context: 128,
        max_sequences: 4,
        preferred_dtype: None,
        kv_blocks_per_stage: Some(128),
        kv_cache_resident: true,
    }
}

#[test]
fn eight_gib_streams_a_single_layer_and_preserves_explicit_kv() {
    let mut req = request(model(), 1);
    req.model.weight_bytes = 14 * GIB;
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 8 * GIB;
    caps.vram_free_bytes = 7 * GIB;
    let devices = [candidate("test", 0, caps)];
    let (plan, streamed) =
        super::plan_with_layer_streaming(&devices, &req, GIB, 2 * GIB, false).unwrap();
    assert!(streamed);
    assert_eq!(plan.stages[0].num_kv_blocks, 128);
    assert_eq!(plan.max_context, 128);
    assert!(matches!(
        super::plan_with_layer_streaming(&devices, &req, 5 * GIB, 2 * GIB, false),
        Err(PlanError::InsufficientMemory(_))
    ));
    req.model.weight_bytes = 3 * GIB;
    assert!(
        !super::plan_with_layer_streaming(&devices, &req, GIB, 2 * GIB, false)
            .unwrap()
            .1
    );
}

fn all_float_caps() -> DeviceCaps {
    caps_with_dtypes(&[KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16, KESTREL_DTYPE_F32])
}

fn expect_ok(devices: &[DeviceCandidate], request: &PlanRequest) -> ExecutionPlan {
    plan_execution(devices, request).expect("plan should succeed")
}

fn expect_err(devices: &[DeviceCandidate], request: &PlanRequest) -> PlanError {
    plan_execution(devices, request).expect_err("plan should fail")
}

#[test]
fn single_stage_defaults_to_f16_and_copies_request_fields() {
    let devices = vec![candidate("plug-a", 2, all_float_caps())];
    let req = request(model(), 1);

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.pipeline_size(), 1);
    assert_eq!(plan.total_layers(), 7);
    assert_eq!(plan.block_size, 16);
    assert_eq!(plan.max_context, 128);
    assert_eq!(plan.max_sequences, 4);
    assert_eq!(plan.stages.len(), 1);
    let stage = &plan.stages[0];
    assert_eq!(stage.stage_index, 0);
    assert_eq!(
        stage.device,
        StageDevice {
            plugin_id: "plug-a".to_string(),
            device_index: 2,
        }
    );
    assert_eq!(stage.start_layer, 0);
    assert_eq!(stage.end_layer, 7);
    assert_eq!(stage.compute_dtype, KESTREL_DTYPE_F16);
    assert_eq!(stage.kv_dtype, KESTREL_DTYPE_F16);
    assert_eq!(stage.num_kv_blocks, 128);
    assert_eq!(stage.max_sequences, 4);
    assert_eq!(stage.max_context, 128);
    assert_eq!(stage.block_size, 16);
}

#[test]
fn single_stage_honors_preferred_f32() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mut req = request(model(), 1);
    req.preferred_dtype = Some(KESTREL_DTYPE_F32);

    let plan = expect_ok(&devices, &req);

    let stage = &plan.stages[0];
    assert_eq!(stage.compute_dtype, KESTREL_DTYPE_F32);
    assert_eq!(stage.kv_dtype, KESTREL_DTYPE_F32);
}

#[test]
fn dtype_falls_back_to_f32_when_only_option() {
    let devices = vec![candidate(
        "plug-a",
        0,
        caps_with_dtypes(&[KESTREL_DTYPE_F32]),
    )];
    let req = request(model(), 1);

    let plan = expect_ok(&devices, &req);

    let stage = &plan.stages[0];
    assert_eq!(stage.compute_dtype, KESTREL_DTYPE_F32);
    assert_eq!(stage.kv_dtype, KESTREL_DTYPE_F32);
}

#[test]
fn dtype_prefers_bf16_over_f32() {
    let devices = vec![candidate(
        "plug-a",
        0,
        caps_with_dtypes(&[KESTREL_DTYPE_BF16, KESTREL_DTYPE_F32]),
    )];
    let req = request(model(), 1);

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.stages[0].compute_dtype, KESTREL_DTYPE_BF16);
    assert_eq!(plan.stages[0].kv_dtype, KESTREL_DTYPE_BF16);
}

#[test]
fn dtype_bf16_only_succeeds() {
    let devices = vec![candidate(
        "plug-a",
        0,
        caps_with_dtypes(&[KESTREL_DTYPE_BF16]),
    )];
    let req = request(model(), 1);

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.stages[0].compute_dtype, KESTREL_DTYPE_BF16);
}

#[test]
fn unsupported_preferred_dtype_fails() {
    let devices = vec![candidate(
        "plug-a",
        0,
        caps_with_dtypes(&[KESTREL_DTYPE_F32]),
    )];
    let mut req = request(model(), 1);
    req.preferred_dtype = Some(KESTREL_DTYPE_F16);

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::Unsupported(_)));
}

#[test]
fn non_float_preferred_dtypes_fail() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    for dtype in [KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_UNKNOWN] {
        let mut req = request(model(), 1);
        req.preferred_dtype = Some(dtype);
        let error = expect_err(&devices, &req);
        assert!(matches!(error, PlanError::Unsupported(_)));
    }
}

#[test]
fn device_without_float_dtype_fails() {
    let devices = vec![candidate("plug-a", 0, caps_with_dtypes(&[]))];
    let req = request(model(), 1);

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::Unsupported(_)));
}

#[test]
fn multi_stage_splits_layers_with_remainder_on_earliest_stages() {
    let devices = vec![
        candidate("plug-a", 0, all_float_caps()),
        candidate("plug-b", 3, all_float_caps()),
        candidate("plug-c", 1, all_float_caps()),
        candidate("unused", 9, all_float_caps()),
    ];
    let mut req = request(model(), 3);
    req.kv_blocks_per_stage = Some(32);

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.pipeline_size(), 3);
    assert_eq!(plan.total_layers(), 7);
    let ranges: Vec<(usize, usize)> = plan
        .stages
        .iter()
        .map(|stage| (stage.start_layer, stage.end_layer))
        .collect();
    assert_eq!(ranges, vec![(0, 3), (3, 5), (5, 7)]);
    let devices: Vec<(&str, u32)> = plan
        .stages
        .iter()
        .map(|stage| (stage.device.plugin_id.as_str(), stage.device.device_index))
        .collect();
    assert_eq!(devices, vec![("plug-a", 0), ("plug-b", 3), ("plug-c", 1)]);
    for (index, stage) in plan.stages.iter().enumerate() {
        assert_eq!(stage.stage_index, index);
        assert_eq!(stage.num_kv_blocks, 32);
    }
}

#[test]
fn multi_stage_heterogeneous_dtypes_follow_device_caps() {
    let devices = vec![
        candidate("plug-a", 0, caps_with_dtypes(&[KESTREL_DTYPE_F16])),
        candidate(
            "plug-b",
            1,
            caps_with_dtypes(&[KESTREL_DTYPE_BF16, KESTREL_DTYPE_F32]),
        ),
        candidate("plug-c", 2, caps_with_dtypes(&[KESTREL_DTYPE_F32])),
    ];
    let req = request(model(), 3);

    let plan = expect_ok(&devices, &req);

    let dtypes: Vec<(u32, u32)> = plan
        .stages
        .iter()
        .map(|stage| (stage.compute_dtype, stage.kv_dtype))
        .collect();
    assert_eq!(
        dtypes,
        vec![
            (KESTREL_DTYPE_F16, KESTREL_DTYPE_F16),
            (KESTREL_DTYPE_BF16, KESTREL_DTYPE_BF16),
            (KESTREL_DTYPE_F32, KESTREL_DTYPE_F32),
        ]
    );
}

#[test]
fn preferred_dtype_must_be_supported_by_every_stage() {
    let devices = vec![
        candidate(
            "plug-a",
            0,
            caps_with_dtypes(&[KESTREL_DTYPE_F32, KESTREL_DTYPE_F16]),
        ),
        candidate("plug-b", 1, caps_with_dtypes(&[KESTREL_DTYPE_F16])),
    ];
    let mut req = request(model(), 2);
    req.preferred_dtype = Some(KESTREL_DTYPE_F32);

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::Unsupported(_)));
}

#[test]
fn explicit_kv_blocks_below_required_fails() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mut req = request(model(), 1);
    req.block_size = 16;
    req.max_context = 100;
    req.max_sequences = 4;
    req.kv_blocks_per_stage = Some(27);

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn explicit_kv_blocks_at_required_boundary_succeeds() {
    let devices = vec![candidate(
        "plug-a",
        0,
        caps_with_dtypes(&[KESTREL_DTYPE_F16]),
    )];
    let mut req = request(model(), 1);
    req.block_size = 16;
    req.max_context = 100;
    req.max_sequences = 4;
    req.kv_blocks_per_stage = Some(28);

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.stages[0].num_kv_blocks, 28);
}

#[test]
fn explicit_kv_blocks_allow_zero_memory_caps() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let req = request(model(), 1);

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.stages[0].num_kv_blocks, 128);
}

#[test]
fn memory_derived_blocks_use_vram_total() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 100_000_000;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = PlanRequest {
        model: PlanModel {
            num_layers: 2,
            num_kv_layers: 2,
            num_kv_heads: 1,
            head_dim: 16,
            weight_bytes: 2_000_000,
        },
        pipeline_stages: 1,
        block_size: 16,
        max_context: 16,
        max_sequences: 1,
        preferred_dtype: None,
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    };

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.stages[0].num_kv_blocks, 42_968);
}

#[test]
fn memory_derived_blocks_prefer_vram_free_over_total() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 100_000_000;
    caps.vram_free_bytes = 10_000_000;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = PlanRequest {
        model: PlanModel {
            num_layers: 2,
            num_kv_layers: 2,
            num_kv_heads: 1,
            head_dim: 16,
            weight_bytes: 2_000_000,
        },
        pipeline_stages: 1,
        block_size: 16,
        max_context: 16,
        max_sequences: 1,
        preferred_dtype: None,
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    };

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.stages[0].num_kv_blocks, 3_417);
}

fn memory_request(weight_bytes: u64, max_context: usize) -> PlanRequest {
    PlanRequest {
        model: PlanModel {
            num_layers: 2,
            num_kv_layers: 2,
            num_kv_heads: 1,
            head_dim: 16,
            weight_bytes,
        },
        pipeline_stages: 1,
        block_size: 16,
        max_context,
        max_sequences: 1,
        preferred_dtype: None,
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    }
}

#[test]
fn fixed_overhead_reduces_memory_derived_blocks() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 100_000_000;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = memory_request(2_000_000, 16);

    let base = expect_ok(&devices, &req);
    let with_overhead = plan_execution_with_fixed_overhead(&devices, &req, 1_024_000)
        .expect("fixed overhead plan should succeed");

    assert_eq!(base.stages[0].num_kv_blocks, 42_968);
    assert_eq!(with_overhead.stages[0].num_kv_blocks, 42_468);
}

#[test]
fn fixed_overhead_exhausting_usable_memory_fails() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 100_000_000;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = memory_request(2_000_000, 16);

    let error = plan_execution_with_fixed_overhead(&devices, &req, 88_000_000)
        .expect_err("fixed overhead exhausting usable memory must fail");

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn fixed_overhead_below_required_capacity_fails() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 1_000_000;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = memory_request(0, 64);

    let error = plan_execution_with_fixed_overhead(&devices, &req, 895_000)
        .expect_err("fixed overhead leaving fewer than required blocks must fail");

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn zero_fixed_overhead_matches_plan_execution() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let req = request(model(), 1);

    assert_eq!(
        plan_execution(&devices, &req).expect("base plan"),
        plan_execution_with_fixed_overhead(&devices, &req, 0).expect("zero overhead plan")
    );
}

#[test]
fn fixed_overhead_stage_weight_overflow_fails() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = GIB;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = memory_request(u64::MAX, 16);

    let error = plan_execution_with_fixed_overhead(&devices, &req, 1)
        .expect_err("weight bytes plus overhead overflow must fail");

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn select_compute_dtype_matches_planner_choice() {
    let candidate = candidate("plug-a", 0, all_float_caps());

    assert_eq!(
        select_compute_dtype(&candidate, None).expect("default dtype"),
        KESTREL_DTYPE_F16
    );
    assert_eq!(
        select_compute_dtype(&candidate, Some(KESTREL_DTYPE_BF16)).expect("preferred dtype"),
        KESTREL_DTYPE_BF16
    );
    assert!(matches!(
        select_compute_dtype(&candidate, Some(KESTREL_DTYPE_FP8_E4M3)),
        Err(PlanError::Unsupported(_))
    ));
}

#[test]
fn memory_derived_blocks_split_weights_across_stages() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 10 * GIB;
    let devices = vec![
        candidate("plug-a", 0, caps.clone()),
        candidate("plug-b", 1, caps),
    ];
    let mut req = request(model(), 2);
    req.kv_blocks_per_stage = None;

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.stages.len(), 2);
    assert_eq!(plan.stages[0].start_layer, 0);
    assert_eq!(plan.stages[0].end_layer, 4);
    assert_eq!(plan.stages[1].start_layer, 4);
    assert_eq!(plan.stages[1].end_layer, 7);
    assert!(plan.stages.iter().all(|stage| stage.num_kv_blocks > 0));
}

#[test]
fn unknown_memory_fails_when_caps_have_zero_vram() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mut req = request(model(), 1);
    req.kv_blocks_per_stage = None;

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::UnknownMemory(_)));
}

#[test]
fn weights_exceeding_usable_memory_fail() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = GIB;
    let devices = vec![candidate("plug-a", 0, caps)];
    let mut req = request(model(), 1);
    req.kv_blocks_per_stage = None;

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn no_block_fits_after_weights_fails() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 50;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = PlanRequest {
        model: PlanModel {
            num_layers: 1,
            num_kv_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            weight_bytes: 0,
        },
        pipeline_stages: 1,
        block_size: 16,
        max_context: 16,
        max_sequences: 1,
        preferred_dtype: None,
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    };

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn memory_derived_capacity_below_required_fails() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = 110;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = PlanRequest {
        model: PlanModel {
            num_layers: 1,
            num_kv_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            weight_bytes: 0,
        },
        pipeline_stages: 1,
        block_size: 16,
        max_context: 32,
        max_sequences: 1,
        preferred_dtype: None,
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    };

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn max_context_not_multiple_of_block_size_rounds_up() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mut req = request(model(), 1);
    req.block_size = 16;
    req.max_context = 17;
    req.max_sequences = 3;
    req.kv_blocks_per_stage = Some(6);

    let plan = expect_ok(&devices, &req);

    assert_eq!(plan.stages[0].num_kv_blocks, 6);
}

#[test]
fn required_kv_blocks_overflow_is_reported() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mut req = request(model(), 1);
    req.block_size = 2;
    req.max_context = usize::MAX;
    req.max_sequences = 2;

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn kv_bytes_per_token_overflow_is_reported() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mut req = request(model(), 1);
    req.model.num_layers = 1;
    req.model.num_kv_layers = 1;
    req.model.num_kv_heads = usize::MAX;
    req.model.head_dim = usize::MAX;

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InvalidArgument(_)));
}

#[test]
fn kv_bytes_per_block_overflow_is_reported() {
    let mut caps = caps_with_dtypes(&[KESTREL_DTYPE_F16]);
    caps.vram_total_bytes = GIB;
    let devices = vec![candidate("plug-a", 0, caps)];
    let req = PlanRequest {
        model: PlanModel {
            num_layers: 1,
            num_kv_layers: 1,
            num_kv_heads: 1,
            head_dim: 16,
            weight_bytes: 0,
        },
        pipeline_stages: 1,
        block_size: usize::MAX,
        max_context: 1,
        max_sequences: 1,
        preferred_dtype: None,
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    };

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InsufficientMemory(_)));
}

#[test]
fn validation_rejects_empty_devices() {
    let req = request(model(), 1);

    let error = expect_err(&[], &req);

    assert!(matches!(error, PlanError::InvalidArgument(_)));
}

#[test]
fn validation_rejects_zero_stages() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mut req = request(model(), 1);
    req.pipeline_stages = 0;

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InvalidArgument(_)));
}

#[test]
fn validation_rejects_too_many_stages_for_devices() {
    let devices = vec![
        candidate("plug-a", 0, all_float_caps()),
        candidate("plug-b", 1, all_float_caps()),
    ];
    let req = request(model(), 3);

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InvalidArgument(_)));
}

#[test]
fn validation_rejects_too_many_stages_for_layers() {
    let devices = vec![
        candidate("plug-a", 0, all_float_caps()),
        candidate("plug-b", 1, all_float_caps()),
        candidate("plug-c", 2, all_float_caps()),
    ];
    let mut model = model();
    model.num_layers = 2;
    model.num_kv_layers = 2;
    let req = request(model, 3);

    let error = expect_err(&devices, &req);

    assert!(matches!(error, PlanError::InvalidArgument(_)));
}

#[test]
fn validation_rejects_zero_request_dimensions() {
    let devices = vec![candidate("plug-a", 0, all_float_caps())];
    let mutations: [fn(&mut PlanRequest); 7] = [
        |req| req.block_size = 0,
        |req| req.max_context = 0,
        |req| req.max_sequences = 0,
        |req| req.model.num_layers = 0,
        |req| req.model.num_kv_layers = 0,
        |req| req.model.num_kv_heads = 0,
        |req| req.model.head_dim = 0,
    ];

    for mutate in mutations {
        let mut req = request(model(), 1);
        mutate(&mut req);
        let error = expect_err(&devices, &req);
        assert!(matches!(error, PlanError::InvalidArgument(_)));
    }
}

mod kv;
