// SPDX-License-Identifier: Apache-2.0

use std::sync::{Mutex, MutexGuard, PoisonError};

use kestrel_model_abi::{
    KESTREL_MODEL_FINISH_LENGTH, KESTREL_MODEL_REQUEST_SIZE, KESTREL_OK, KestrelModelApi,
    KestrelModelBatchArgs, KestrelModelEngine, KestrelModelMediaItem, KestrelStatus,
};

use super::{ModelEngine, ModelGenerateRequest, ModelMediaItem};
use crate::error::BackendError;
use crate::model::package::ModelPackageInner;

static CAPTURE_LOCK: Mutex<()> = Mutex::new(());
static CAPTURED: Mutex<Option<CapturedMedia>> = Mutex::new(None);

#[derive(Debug, Clone, PartialEq, Eq)]
struct CapturedMedia {
    request_struct_size: u32,
    media_count: u32,
    item: Option<KestrelModelMediaItemSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct KestrelModelMediaItemSnapshot {
    struct_size: u32,
    flags: u32,
    media_index: u32,
    kind: u32,
    width: u32,
    height: u32,
    frame_count: u32,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    token_offset: u32,
    token_count: u32,
    visual_token_count: u32,
    reserved0: u32,
    content_hash: u64,
    pixels: Vec<u8>,
    positions: Vec<u32>,
}

fn lock_capture() -> MutexGuard<'static, ()> {
    CAPTURE_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

unsafe extern "C" fn capture_media_generate(
    _engine: *mut KestrelModelEngine,
    args: *const KestrelModelBatchArgs,
) -> KestrelStatus {
    if args.is_null() {
        return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: host passes a fully initialized batch args struct for the call duration.
    let args = unsafe { &*args };
    if args.requests.is_null() || args.outputs.is_null() || args.num_requests != 1 {
        return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: arrays contain num_requests entries for the call duration.
    let request = unsafe { &*args.requests };
    if request.struct_size != KESTREL_MODEL_REQUEST_SIZE {
        return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
    }
    let item = if request.media_count == 0 {
        if !request.media.is_null() {
            return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
        }
        None
    } else {
        if request.media_count != 1 || request.media.is_null() {
            return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
        }
        // SAFETY: request.media points to media_count entries for this call.
        let raw = unsafe { &*request.media };
        if (raw.struct_size as usize) < std::mem::size_of::<KestrelModelMediaItem>()
            || raw.flags != 0
            || raw.reserved0 != 0
        {
            return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
        }
        let pixels = if raw.pixels.length == 0 {
            Vec::new()
        } else {
            if raw.pixels.data.is_null() {
                return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
            }
            // SAFETY: pixels data covers raw.pixels.length bytes for the call.
            unsafe { std::slice::from_raw_parts(raw.pixels.data, raw.pixels.length as usize) }
                .to_vec()
        };
        let positions = if raw.visual_token_positions.length == 0 {
            Vec::new()
        } else {
            if raw.visual_token_positions.data.is_null() {
                return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
            }
            // SAFETY: positions span covers length u32 values for the call.
            unsafe {
                std::slice::from_raw_parts(
                    raw.visual_token_positions.data,
                    raw.visual_token_positions.length as usize,
                )
            }
            .to_vec()
        };
        Some(KestrelModelMediaItemSnapshot {
            struct_size: raw.struct_size,
            flags: raw.flags,
            media_index: raw.media_index,
            kind: raw.kind,
            width: raw.width,
            height: raw.height,
            frame_count: raw.frame_count,
            grid_t: raw.grid_t,
            grid_h: raw.grid_h,
            grid_w: raw.grid_w,
            token_offset: raw.token_offset,
            token_count: raw.token_count,
            visual_token_count: raw.visual_token_count,
            reserved0: raw.reserved0,
            content_hash: raw.content_hash,
            pixels,
            positions,
        })
    };
    *CAPTURED.lock().unwrap_or_else(PoisonError::into_inner) = Some(CapturedMedia {
        request_struct_size: request.struct_size,
        media_count: request.media_count,
        item,
    });
    // SAFETY: outputs has one writable entry; host guarantees capacity.
    let output = unsafe { &mut *args.outputs };
    if output.tokens_capacity < 1 || output.tokens.is_null() {
        return kestrel_model_abi::KESTREL_ERR_INVALID_ARG;
    }
    // SAFETY: output capacity was validated above.
    unsafe { *output.tokens = 7 };
    output.tokens_len = 1;
    output.finish_reason = KESTREL_MODEL_FINISH_LENGTH;
    KESTREL_OK
}

fn make_engine() -> ModelEngine {
    let mut api = KestrelModelApi::new();
    api.engine_generate = Some(capture_media_generate);
    ModelEngine::new(
        ModelPackageInner::for_test_with_api(api),
        std::ptr::null_mut(),
    )
}

fn media() -> ModelMediaItem {
    ModelMediaItem {
        media_index: 0,
        kind: 0,
        width: 2,
        height: 1,
        frame_count: 1,
        content_hash: 0,
        grid_t: 1,
        grid_h: 1,
        grid_w: 1,
        token_offset: 1,
        token_count: 3,
        pixels: vec![255, 0, 0, 0, 255, 0],
        visual_token_positions: vec![2],
    }
}

fn request(media: Vec<ModelMediaItem>) -> ModelGenerateRequest {
    ModelGenerateRequest {
        prompt: vec![10, 11, 12, 13, 14, 15, 16, 17],
        max_new_tokens: 1,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: 0,
        stop_tokens: Vec::new(),
        session_id: 0,
        thinking_budget: None,
        media,
    }
}

#[test]
fn generate_forwards_v1_4_media_items_to_ffi() {
    let _guard = lock_capture();
    *CAPTURED.lock().unwrap_or_else(PoisonError::into_inner) = None;
    let mut engine = make_engine();
    let outputs = engine
        .generate(&[request(vec![media()])])
        .expect("generate with media");
    assert_eq!(outputs[0].tokens, vec![7]);
    let captured = CAPTURED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
        .expect("captured media");
    assert_eq!(captured.request_struct_size, KESTREL_MODEL_REQUEST_SIZE);
    assert_eq!(captured.media_count, 1);
    let item = captured.item.expect("media item");
    assert_eq!(
        item.struct_size,
        std::mem::size_of::<KestrelModelMediaItem>() as u32
    );
    assert_eq!(item.flags, 0);
    assert_eq!(item.media_index, 0);
    assert_eq!(item.kind, 0);
    assert_eq!(item.width, 2);
    assert_eq!(item.height, 1);
    assert_eq!(item.frame_count, 1);
    assert_eq!((item.grid_t, item.grid_h, item.grid_w), (1, 1, 1));
    assert_eq!((item.token_offset, item.token_count), (1, 3));
    assert_eq!(item.visual_token_count, 1);
    assert_eq!(item.pixels, vec![255, 0, 0, 0, 255, 0]);
    assert_eq!(item.positions, vec![2]);

    *CAPTURED.lock().unwrap_or_else(PoisonError::into_inner) = None;
    engine
        .generate(&[request(Vec::new())])
        .expect("generate without media");
    let captured = CAPTURED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
        .expect("captured empty media");
    assert_eq!(captured.media_count, 0);
    assert!(captured.item.is_none());
}

#[test]
fn generate_rejects_invalid_media_before_ffi() {
    let _guard = lock_capture();
    let mut engine = make_engine();
    let cases: Vec<ModelMediaItem> = vec![
        ModelMediaItem { kind: 9, ..media() },
        ModelMediaItem {
            width: 0,
            ..media()
        },
        ModelMediaItem {
            frame_count: 0,
            ..media()
        },
        ModelMediaItem {
            pixels: vec![1, 2, 3],
            ..media()
        },
        ModelMediaItem {
            token_offset: 7,
            token_count: 3,
            ..media()
        },
        ModelMediaItem {
            visual_token_positions: vec![8],
            ..media()
        },
        ModelMediaItem {
            grid_w: 0,
            ..media()
        },
    ];
    for bad in cases {
        let error = engine
            .generate(&[request(vec![bad])])
            .expect_err("invalid media must be rejected");
        assert!(
            matches!(error, BackendError::InvalidArgument { .. }),
            "unexpected error: {error:?}"
        );
    }
    let duplicate = [media(), media()];
    let error = engine
        .generate(&[request(duplicate.to_vec())])
        .expect_err("duplicate media index must be rejected");
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
}
