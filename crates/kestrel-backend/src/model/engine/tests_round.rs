// SPDX-License-Identifier: Apache-2.0

//! Round-admission (`engine_generate_round`) host tests.

use kestrel_model_abi::{
    KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_MODEL_ABI_MINOR,
    KESTREL_MODEL_FINISH_LENGTH, KESTREL_MODEL_FINISH_STOP_TOKEN, KESTREL_MODEL_ROUND_ADMIT_SIZE,
    KESTREL_OK, KestrelModelApi, KestrelModelEngine, KestrelModelRoundBatchArgs, KestrelStatus,
};

use super::tests::{make_engine, request};
use super::{ModelFinishReason, ModelGenerateOutput, ModelGenerateRequest};
use crate::model::{ModelRoundWindow, RoundHandlers};

fn round_api() -> KestrelModelApi {
    let mut api = KestrelModelApi::new();
    api.abi_minor = KESTREL_MODEL_ABI_MINOR;
    api.engine_generate_round = Some(fake_engine_generate_round);
    api
}

/// Round-capable fake: completes the initial entry, then admits one entry
/// through an admit window and completes that too.
unsafe extern "C" fn fake_engine_generate_round(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelRoundBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a fully initialized round batch args struct.
    let args = unsafe { &*args };
    if args.capacity != 2 || args.num_requests != 1 {
        return KESTREL_ERR_INVALID_ARG;
    }
    let Some(admit) = args.admit_requests else {
        return KESTREL_ERR_INVALID_ARG;
    };
    let Some(finish) = args.on_finish else {
        return KESTREL_ERR_INVALID_ARG;
    };
    let Some(on_token) = args.on_token else {
        return KESTREL_ERR_INVALID_ARG;
    };
    for token in [11u32, 12] {
        // SAFETY: host supplies a valid callback and user data for the call.
        unsafe { on_token(args.user_data, 0, token) };
    }
    // SAFETY: outputs has capacity entries; entry 0 is initialized by the host
    // with a token buffer of at least max_new_tokens (2).
    let output0 = unsafe { &mut *args.outputs };
    unsafe {
        *output0.tokens = 11;
        *output0.tokens.add(1) = 12;
    }
    output0.tokens_len = 2;
    output0.finish_reason = KESTREL_MODEL_FINISH_LENGTH;
    // SAFETY: finish is the host callback and arguments are the entry index and reason.
    unsafe { finish(args.user_data, 0, KESTREL_MODEL_FINISH_LENGTH) };

    let mut window = kestrel_model_abi::KestrelModelRoundAdmit {
        struct_size: KESTREL_MODEL_ROUND_ADMIT_SIZE,
        flags: 0,
        index: 1,
        max_count: 1,
        count: 0,
        reserved0: 0,
    };
    // SAFETY: window is a valid non-null struct and admit is the host callback.
    if unsafe { admit(args.admit_user_data, &mut window) } != KESTREL_OK {
        return KESTREL_ERR_INTERNAL;
    }
    if window.count != 1 {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: the host filled entry 1's request and output buffers.
    unsafe { on_token(args.user_data, 1, 21) };
    // SAFETY: outputs has capacity entries; entry 1 is initialized by the host.
    let output1 = unsafe { &mut *args.outputs.add(1) };
    unsafe { *output1.tokens = 21 };
    output1.tokens_len = 1;
    output1.finish_reason = KESTREL_MODEL_FINISH_STOP_TOKEN;
    // SAFETY: finish is the host callback and arguments are the entry index and reason.
    unsafe { finish(args.user_data, 1, KESTREL_MODEL_FINISH_STOP_TOKEN) };
    KESTREL_OK
}

#[test]
fn generate_round_admits_a_second_entry_through_the_window() {
    let mut engine = make_engine(round_api());
    assert!(engine.round_capable());
    let mut tokens: Vec<(usize, u32)> = Vec::new();
    let mut finished: Vec<(usize, Vec<u32>, ModelFinishReason)> = Vec::new();
    let mut admitted = 0usize;
    let mut admit = |window: ModelRoundWindow, out: &mut Vec<ModelGenerateRequest>| {
        admitted += 1;
        assert_eq!(window.index, 1);
        assert_eq!(window.max_count, 1);
        out.push(request(vec![40], 1, Vec::new()));
        Ok(())
    };
    let mut on_token = |entry: usize, token: u32| tokens.push((entry, token));
    let mut on_finish = |entry: usize, output: ModelGenerateOutput| {
        finished.push((entry, output.tokens, output.finish_reason));
    };
    engine
        .generate_round(
            2,
            &[request(vec![10], 2, Vec::new())],
            RoundHandlers {
                admit: &mut admit,
                on_token: &mut on_token,
                on_finish: &mut on_finish,
            },
        )
        .expect("round batch");
    assert_eq!(admitted, 1);
    assert_eq!(tokens, vec![(0, 11), (0, 12), (1, 21)]);
    assert_eq!(finished.len(), 2);
    assert_eq!(finished[0], (0, vec![11, 12], ModelFinishReason::Length));
    assert_eq!(finished[1], (1, vec![21], ModelFinishReason::StopToken));
}

#[test]
fn generate_round_falls_back_for_packages_without_the_round_entry() {
    let mut engine = make_engine(super::tests::fake_api());
    assert!(!engine.round_capable());
    let mut finished: Vec<usize> = Vec::new();
    let mut admit = |_window: ModelRoundWindow, _out: &mut Vec<ModelGenerateRequest>| {
        panic!("fallback must not admit new entries");
    };
    let mut on_token = |_entry: usize, _token: u32| {};
    let mut on_finish = |entry: usize, _output: ModelGenerateOutput| finished.push(entry);
    engine
        .generate_round(
            2,
            &[
                request(vec![10], 2, Vec::new()),
                request(vec![7], 1, Vec::new()),
            ],
            RoundHandlers {
                admit: &mut admit,
                on_token: &mut on_token,
                on_finish: &mut on_finish,
            },
        )
        .expect("fallback batch");
    assert_eq!(finished, vec![0, 1]);
}

/// Round-capable fake that reuses a freed entry: it finishes entry 0, admits a
/// new request into the same index, and finishes that too.
unsafe extern "C" fn fake_engine_reuses_finished_entry(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelRoundBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a fully initialized round batch args struct.
    let args = unsafe { &*args };
    let (Some(admit), Some(finish), Some(on_token)) =
        (args.admit_requests, args.on_finish, args.on_token)
    else {
        return KESTREL_ERR_INVALID_ARG;
    };
    // SAFETY: outputs has capacity entries; entry 0 is initialized by the host.
    let output0 = unsafe { &mut *args.outputs };
    unsafe { *output0.tokens = 5 };
    output0.tokens_len = 1;
    output0.finish_reason = KESTREL_MODEL_FINISH_LENGTH;
    // SAFETY: host callback with a valid entry index and reason.
    unsafe { finish(args.user_data, 0, KESTREL_MODEL_FINISH_LENGTH) };
    for round in 0..2u32 {
        let mut window = kestrel_model_abi::KestrelModelRoundAdmit {
            struct_size: KESTREL_MODEL_ROUND_ADMIT_SIZE,
            flags: 0,
            index: 0,
            max_count: 1,
            count: 0,
            reserved0: 0,
        };
        // SAFETY: window is a valid struct and admit is the host callback.
        if unsafe { admit(args.admit_user_data, &mut window) } != KESTREL_OK {
            return KESTREL_ERR_INTERNAL;
        }
        if window.count != 1 {
            return KESTREL_ERR_INVALID_ARG;
        }
        // SAFETY: the host filled entry 0 again and its output buffers.
        unsafe { on_token(args.user_data, 0, 30 + round) };
        let output = unsafe { &mut *args.outputs };
        unsafe { *output.tokens = 30 + round };
        output.tokens_len = 1;
        output.finish_reason = KESTREL_MODEL_FINISH_LENGTH;
        // SAFETY: host callback with a valid entry index and reason.
        unsafe { finish(args.user_data, 0, KESTREL_MODEL_FINISH_LENGTH) };
    }
    KESTREL_OK
}

#[test]
fn generate_round_reuses_a_finished_entry_index() {
    let mut api = KestrelModelApi::new();
    api.abi_minor = KESTREL_MODEL_ABI_MINOR;
    api.engine_generate_round = Some(fake_engine_reuses_finished_entry);
    let mut engine = make_engine(api);
    let mut admitted_requests = 0usize;
    let mut finished: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut admit = |window: ModelRoundWindow, out: &mut Vec<ModelGenerateRequest>| {
        assert_eq!(window.index, 0);
        assert_eq!(window.max_count, 1);
        admitted_requests += 1;
        out.push(request(vec![50 + admitted_requests as u32], 1, Vec::new()));
        Ok(())
    };
    let mut on_token = |_entry: usize, _token: u32| {};
    let mut on_finish = |entry: usize, output: ModelGenerateOutput| {
        finished.push((entry, output.tokens));
    };
    engine
        .generate_round(
            1,
            &[request(vec![10], 1, Vec::new())],
            RoundHandlers {
                admit: &mut admit,
                on_token: &mut on_token,
                on_finish: &mut on_finish,
            },
        )
        .expect("round batch with entry reuse");
    assert_eq!(admitted_requests, 2);
    assert_eq!(finished, vec![(0, vec![5]), (0, vec![30]), (0, vec![31])]);
}

#[test]
fn generate_round_reports_the_callback_error_message() {
    let mut api = KestrelModelApi::new();
    api.abi_minor = KESTREL_MODEL_ABI_MINOR;
    api.engine_generate_round = Some(fake_engine_admits_once);
    let mut engine = make_engine(api);
    let mut admit = |_window: ModelRoundWindow, _out: &mut Vec<ModelGenerateRequest>| {
        Err(crate::error::BackendError::invalid_argument(
            "queue is full",
        ))
    };
    let mut on_token = |_entry: usize, _token: u32| {};
    let mut on_finish = |_entry: usize, _output: ModelGenerateOutput| {};
    let error = engine
        .generate_round(
            2,
            &[request(vec![10], 1, Vec::new())],
            RoundHandlers {
                admit: &mut admit,
                on_token: &mut on_token,
                on_finish: &mut on_finish,
            },
        )
        .expect_err("admit error must fail the batch");
    let message = error.to_string();
    assert!(
        message.contains("queue is full"),
        "callback error detail must survive: {message}"
    );
}

/// Round-capable fake that opens one admission window and stops.
unsafe extern "C" fn fake_engine_admits_once(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelRoundBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a fully initialized round batch args struct.
    let args = unsafe { &*args };
    let Some(admit) = args.admit_requests else {
        return KESTREL_ERR_INVALID_ARG;
    };
    let mut window = kestrel_model_abi::KestrelModelRoundAdmit {
        struct_size: KESTREL_MODEL_ROUND_ADMIT_SIZE,
        flags: 0,
        index: 1,
        max_count: 1,
        count: 0,
        reserved0: 0,
    };
    // SAFETY: window is a valid struct and admit is the host callback.
    unsafe { admit(args.admit_user_data, &mut window) };
    KESTREL_OK
}
