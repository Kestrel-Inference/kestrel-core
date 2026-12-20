use super::{validate_engine_config, validate_stage_plan};
use crate::types::{EngineConfig, EngineError};
use kestrel_plan::{ExecutionPlan, StageDevice, StagePlan};

fn config() -> EngineConfig {
    EngineConfig {
        post_load_vram_reserve_bytes: 0,
        model_options: Default::default(),
        max_context: 64,
        max_sequences: 2,
        block_size: 8,
        compute_dtype: None,
        kv_blocks_override: None,
    }
}

#[test]
fn validate_accepts_positive_config() {
    assert!(validate_engine_config(&config()).is_ok());
}

#[test]
fn validate_rejects_zero_dimensions() {
    for mutate in [
        |config: &mut EngineConfig| config.max_context = 0,
        |config: &mut EngineConfig| config.max_sequences = 0,
        |config: &mut EngineConfig| config.block_size = 0,
        |config: &mut EngineConfig| config.kv_blocks_override = Some(0),
    ] {
        let mut value = config();
        mutate(&mut value);
        let error = validate_engine_config(&value).expect_err("zero field must fail");
        assert!(matches!(error, EngineError::InvalidArgument(_)));
    }
}

fn stage(index: usize, start: usize, end: usize) -> StagePlan {
    StagePlan {
        stage_index: index,
        device: StageDevice {
            plugin_id: "ref".to_string(),
            device_index: 0,
        },
        start_layer: start,
        end_layer: end,
        compute_dtype: kestrel_backend_abi::KESTREL_DTYPE_F32,
        kv_dtype: kestrel_backend_abi::KESTREL_DTYPE_F32,
        num_kv_blocks: 8,
        max_sequences: 2,
        max_context: 64,
        block_size: 8,
    }
}

fn plan(stages: Vec<StagePlan>) -> ExecutionPlan {
    ExecutionPlan {
        stages,
        block_size: 8,
        max_context: 64,
        max_sequences: 2,
    }
}

#[test]
fn validate_stage_plan_accepts_contiguous_coverage() {
    let plan = plan(vec![stage(0, 0, 1), stage(1, 1, 2)]);
    assert!(validate_stage_plan(&plan, 2, 2).is_ok());
}

#[test]
fn validate_stage_plan_rejects_count_gap_and_range_errors() {
    let contiguous = plan(vec![stage(0, 0, 1), stage(1, 1, 2)]);
    assert!(matches!(
        validate_stage_plan(&contiguous, 1, 2),
        Err(EngineError::Unsupported(_))
    ));
    assert!(matches!(
        validate_stage_plan(&contiguous, 2, 3),
        Err(EngineError::Unsupported(_))
    ));
    let gap = plan(vec![stage(0, 0, 1), stage(1, 2, 3)]);
    assert!(matches!(
        validate_stage_plan(&gap, 2, 3),
        Err(EngineError::Unsupported(_))
    ));
    let bad_index = plan(vec![stage(1, 0, 1), stage(1, 1, 2)]);
    assert!(matches!(
        validate_stage_plan(&bad_index, 2, 2),
        Err(EngineError::Unsupported(_))
    ));
    let empty_range = plan(vec![stage(0, 1, 1)]);
    assert!(matches!(
        validate_stage_plan(&empty_range, 1, 1),
        Err(EngineError::Unsupported(_))
    ));
}
