// SPDX-License-Identifier: Apache-2.0

use std::ptr::NonNull;
use std::sync::Arc;

use kestrel_backend_abi::{
    KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32, KESTREL_ERR_UNSUPPORTED, KESTREL_QUANT_GGUF_IQ1_M,
    KESTREL_QUANT_GGUF_IQ1_S, KESTREL_QUANT_GGUF_IQ2_S, KESTREL_QUANT_GGUF_IQ2_XS,
    KESTREL_QUANT_GGUF_IQ2_XXS, KESTREL_QUANT_GGUF_IQ3_S, KESTREL_QUANT_GGUF_IQ3_XXS,
    KESTREL_QUANT_GGUF_IQ4_NL, KESTREL_QUANT_GGUF_IQ4_XS, KESTREL_QUANT_GGUF_Q2_K,
    KESTREL_QUANT_GGUF_Q3_K, KESTREL_QUANT_GGUF_Q4_0, KESTREL_QUANT_GGUF_Q4_1,
    KESTREL_QUANT_GGUF_Q4_K, KESTREL_QUANT_GGUF_Q5_0, KESTREL_QUANT_GGUF_Q5_1,
    KESTREL_QUANT_GGUF_Q5_K, KESTREL_QUANT_GGUF_Q6_K, KESTREL_QUANT_GGUF_Q8_0,
    KESTREL_QUANT_GGUF_Q8_1, KESTREL_QUANT_GGUF_Q8_K, KESTREL_QUANT_MXFP4,
    KESTREL_QUANT_MXFP8_E4M3, KESTREL_QUANT_MXFP8_E5M2, KESTREL_QUANT_NONE, KESTREL_QUANT_NVFP4,
    KestrelBackendApi, KestrelBuffer, KestrelExpertPool, KestrelPreparedWeight,
};

use super::{
    ExpertPool, ExpertPoolLayout, ExpertUpload, HostQuantKind, HostQuantMatrix,
    MoeForwardCachedArgs, MoeRouteArgs,
};
use crate::error::BackendError;
use crate::handles::{Buffer, Context, PreparedWeight, Stream};
use crate::inner::ContextInner;
use crate::view::TensorView;

mod cached;
mod create;
mod route;
mod upload;

const TEST_BYTES: u64 = 4096;
const HIDDEN: u32 = 32;
const INTERMEDIATE: u32 = 32;
const EXPERTS: u32 = 2;
const TOP_K: u32 = 2;

struct Fixture {
    inner: Arc<ContextInner>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            inner: ContextInner::for_test(),
        }
    }

    fn with_api(api: KestrelBackendApi) -> Self {
        Self {
            inner: ContextInner::for_test_with_api(api),
        }
    }

    fn context(&self) -> Context {
        Context {
            inner: Arc::clone(&self.inner),
        }
    }

    fn stream(&self) -> Stream {
        Stream::new(Arc::clone(&self.inner), std::ptr::null_mut())
    }

    fn buffer(&self) -> Buffer {
        let raw = NonNull::<KestrelBuffer>::dangling().as_ptr();
        Buffer::new(Arc::clone(&self.inner), raw, TEST_BYTES)
    }

    fn weight(&self) -> PreparedWeight {
        self.weight_at(NonNull::<KestrelPreparedWeight>::dangling().as_ptr())
    }

    fn weight_at(&self, raw: *mut KestrelPreparedWeight) -> PreparedWeight {
        PreparedWeight::new(Arc::clone(&self.inner), raw)
    }

    fn pool(&self, layout: ExpertPoolLayout, max_slots: u32) -> ExpertPool {
        self.pool_at(
            NonNull::<KestrelExpertPool>::dangling().as_ptr(),
            layout,
            max_slots,
        )
    }

    fn pool_at(
        &self,
        raw: *mut KestrelExpertPool,
        layout: ExpertPoolLayout,
        max_slots: u32,
    ) -> ExpertPool {
        ExpertPool::new(self.context(), raw, layout, max_slots)
    }
}

fn view<'a>(buffer: &'a Buffer, dtype: u32, shape: &[u64]) -> TensorView<'a> {
    TensorView::dense(buffer, dtype, shape).expect("valid test view")
}

fn w4_layout() -> ExpertPoolLayout {
    ExpertPoolLayout {
        gate_up_rows: 2 * INTERMEDIATE,
        gate_up_cols: HIDDEN,
        down_rows: HIDDEN,
        down_cols: INTERMEDIATE,
        quant_kind: HostQuantKind::W4Group32,
    }
}

fn w8_layout() -> ExpertPoolLayout {
    ExpertPoolLayout {
        quant_kind: HostQuantKind::W8PerChannel,
        ..w4_layout()
    }
}

fn upload_layout(kind: HostQuantKind) -> ExpertPoolLayout {
    ExpertPoolLayout {
        gate_up_rows: 8,
        gate_up_cols: 32,
        down_rows: 4,
        down_cols: 32,
        quant_kind: kind,
    }
}

fn matrix<'a>(
    kind: HostQuantKind,
    rows: u32,
    cols: u32,
    data: &'a [u8],
    scales: &'a [u8],
) -> HostQuantMatrix<'a> {
    HostQuantMatrix {
        kind,
        rows,
        cols,
        cache_key: 0x55,
        data,
        scales,
    }
}

fn upload_data(kind: HostQuantKind, rows: u32, cols: u32) -> (Vec<u8>, Vec<u8>) {
    let (data_bytes, scale_bytes) = kind
        .expected_bytes(rows, cols)
        .expect("expected upload byte counts");
    (
        vec![1u8; data_bytes as usize],
        vec![2u8; scale_bytes as usize],
    )
}

fn route_args<'a>(
    buffers: &'a [Buffer; 3],
    router: &'a PreparedWeight,
    norm: bool,
) -> MoeRouteArgs<'a> {
    MoeRouteArgs {
        hidden: view(&buffers[0], KESTREL_DTYPE_F32, &[1, HIDDEN as u64]),
        router_weight: router,
        selected_idx: view(&buffers[1], KESTREL_DTYPE_UINT32, &[1, TOP_K as u64]),
        selected_prob: view(&buffers[2], KESTREL_DTYPE_F32, &[1, TOP_K as u64]),
        num_experts: EXPERTS,
        top_k: TOP_K,
        hidden_size: HIDDEN,
        norm_topk_prob: norm,
    }
}

fn cached_args<'a>(
    buffers: &'a [Buffer; 5],
    pool: &'a ExpertPool,
    shared_gate_up: Option<&'a PreparedWeight>,
    shared_down: Option<&'a PreparedWeight>,
    shared_gate_weight: Option<&'a PreparedWeight>,
) -> MoeForwardCachedArgs<'a> {
    MoeForwardCachedArgs {
        hidden: view(&buffers[0], KESTREL_DTYPE_F32, &[1, HIDDEN as u64]),
        out: view(&buffers[1], KESTREL_DTYPE_F32, &[1, HIDDEN as u64]),
        selected_idx: view(&buffers[2], KESTREL_DTYPE_UINT32, &[1, TOP_K as u64]),
        selected_prob: view(&buffers[3], KESTREL_DTYPE_F32, &[1, TOP_K as u64]),
        expert_slots: view(&buffers[4], KESTREL_DTYPE_UINT32, &[EXPERTS as u64]),
        pool,
        shared_gate_up,
        shared_down,
        shared_gate_weight,
        num_experts: EXPERTS,
        top_k: TOP_K,
        moe_intermediate_size: INTERMEDIATE,
        shared_intermediate_size: INTERMEDIATE,
        hidden_size: HIDDEN,
    }
}

fn assert_invalid(result: Result<(), BackendError>, needle: &str) {
    let error = result.expect_err(needle);
    assert!(matches!(error, BackendError::InvalidArgument { .. }));
    assert!(
        error.to_string().contains(needle),
        "error {error:?} should contain {needle:?}"
    );
}

fn assert_unsupported<T: std::fmt::Debug>(
    result: Result<T, BackendError>,
    expected_operation: &'static str,
) {
    let error = result.expect_err("missing optional vtable entry should be unsupported");
    match error {
        BackendError::Status {
            operation,
            code,
            name,
        } => {
            assert_eq!(operation, expected_operation);
            assert_eq!(code, KESTREL_ERR_UNSUPPORTED);
            assert_eq!(name, "KESTREL_ERR_UNSUPPORTED");
        }
        other => panic!("expected Status UNSUPPORTED, got {other:?}"),
    }
}

#[test]
fn host_matrix_helper_validates_exact_sizes() {
    use super::validate::validate_host_matrix;
    use kestrel_backend_abi::{KESTREL_QUANT_BLOCK_SCALED, KESTREL_QUANT_PER_CHANNEL};

    let layout = upload_layout(HostQuantKind::W8PerChannel);
    let (data, scales) = upload_data(layout.quant_kind, layout.gate_up_rows, layout.gate_up_cols);
    let matrix = matrix(
        layout.quant_kind,
        layout.gate_up_rows,
        layout.gate_up_cols,
        &data,
        &scales,
    );
    validate_host_matrix(
        "expert_pool_upload",
        "gate_up",
        &matrix,
        layout.gate_up_rows,
        layout.gate_up_cols,
        layout.quant_kind,
    )
    .expect("valid host matrix");
    assert_eq!(
        HostQuantKind::W4Group32.abi_quant_kind(),
        KESTREL_QUANT_BLOCK_SCALED
    );
    assert_eq!(
        HostQuantKind::W8PerChannel.abi_quant_kind(),
        KESTREL_QUANT_PER_CHANNEL
    );
    assert_eq!(HostQuantKind::W4Group32.group_size(), 32);
    assert_eq!(HostQuantKind::W8PerChannel.group_size(), 0);
}

#[test]
fn host_quant_kind_maps_native_formats_and_block_sizes() {
    let cases = [
        (HostQuantKind::GgufQ4_0, KESTREL_QUANT_GGUF_Q4_0, 32u32),
        (HostQuantKind::GgufQ4_1, KESTREL_QUANT_GGUF_Q4_1, 32),
        (HostQuantKind::GgufQ5_0, KESTREL_QUANT_GGUF_Q5_0, 32),
        (HostQuantKind::GgufQ5_1, KESTREL_QUANT_GGUF_Q5_1, 32),
        (HostQuantKind::GgufQ8_0, KESTREL_QUANT_GGUF_Q8_0, 32),
        (HostQuantKind::GgufQ8_1, KESTREL_QUANT_GGUF_Q8_1, 32),
        (HostQuantKind::GgufQ2_K, KESTREL_QUANT_GGUF_Q2_K, 256),
        (HostQuantKind::GgufQ3_K, KESTREL_QUANT_GGUF_Q3_K, 256),
        (HostQuantKind::GgufQ4_K, KESTREL_QUANT_GGUF_Q4_K, 256),
        (HostQuantKind::GgufQ5_K, KESTREL_QUANT_GGUF_Q5_K, 256),
        (HostQuantKind::GgufQ6_K, KESTREL_QUANT_GGUF_Q6_K, 256),
        (HostQuantKind::GgufQ8_K, KESTREL_QUANT_GGUF_Q8_K, 256),
        (HostQuantKind::GgufIQ4_NL, KESTREL_QUANT_GGUF_IQ4_NL, 32),
        (HostQuantKind::GgufIQ4_XS, KESTREL_QUANT_GGUF_IQ4_XS, 256),
        (HostQuantKind::GgufIQ3_XXS, KESTREL_QUANT_GGUF_IQ3_XXS, 256),
        (HostQuantKind::GgufIQ3_S, KESTREL_QUANT_GGUF_IQ3_S, 256),
        (HostQuantKind::GgufIQ2_XXS, KESTREL_QUANT_GGUF_IQ2_XXS, 256),
        (HostQuantKind::GgufIQ2_XS, KESTREL_QUANT_GGUF_IQ2_XS, 256),
        (HostQuantKind::GgufIQ2_S, KESTREL_QUANT_GGUF_IQ2_S, 256),
        (HostQuantKind::GgufIQ1_S, KESTREL_QUANT_GGUF_IQ1_S, 256),
        (HostQuantKind::GgufIQ1_M, KESTREL_QUANT_GGUF_IQ1_M, 256),
        (HostQuantKind::MxFp4E2M1, KESTREL_QUANT_MXFP4, 32),
        (HostQuantKind::MxFp8E4M3, KESTREL_QUANT_MXFP8_E4M3, 32),
        (HostQuantKind::MxFp8E5M2, KESTREL_QUANT_MXFP8_E5M2, 32),
    ];
    for (kind, abi, block_elements) in cases {
        assert!(kind.is_native(), "{kind:?}");
        assert_eq!(kind.abi_quant_kind(), abi);
        assert_eq!(HostQuantKind::from_abi_quant_kind(abi), Some(kind));
        assert_eq!(kind.group_size(), block_elements);
        let (elements, block_bytes) = kind.native_block_info().expect("native block info");
        assert_eq!(elements, block_elements);
        let (data, scales) = kind.expected_bytes(2, 3 * block_elements).expect("bytes");
        assert_eq!(scales, 0);
        assert_eq!(data, u64::from(2 * 3 * block_bytes));
        assert!(kind.expected_bytes(2, block_elements - 1).is_err());
    }
    assert_eq!(HostQuantKind::from_abi_quant_kind(KESTREL_QUANT_NONE), None);
    assert_eq!(HostQuantKind::from_abi_quant_kind(99), None);
    for kind in [HostQuantKind::W4Group32, HostQuantKind::W8PerChannel] {
        assert!(!kind.is_native());
        assert!(kind.native_block_info().is_none());
    }
}

#[test]
fn nvfp4_host_kind_layout_and_validation() {
    assert_eq!(HostQuantKind::Nvfp4.abi_quant_kind(), KESTREL_QUANT_NVFP4);
    assert_eq!(
        HostQuantKind::from_abi_quant_kind(KESTREL_QUANT_NVFP4),
        Some(HostQuantKind::Nvfp4)
    );
    assert_eq!(HostQuantKind::Nvfp4.group_size(), 16);
    assert!(!HostQuantKind::Nvfp4.is_native());
    assert!(HostQuantKind::Nvfp4.native_block_info().is_none());
    assert_eq!(
        HostQuantKind::Nvfp4
            .expected_bytes(4, 32)
            .expect("nvfp4 bytes"),
        (4 * 16, 4 * 2 + 4)
    );
    assert!(HostQuantKind::Nvfp4.expected_bytes(4, 24).is_err());

    let data = vec![0u8; 4 * 16];
    let mut scales = vec![0x38u8; 4 * 2];
    scales.extend_from_slice(&2.5f32.to_le_bytes());
    let matrix = HostQuantMatrix::nvfp4(4, 32, 7, &data, &scales).expect("valid nvfp4 matrix");
    assert_eq!(matrix.kind, HostQuantKind::Nvfp4);
    assert_eq!(matrix.scales.len(), 12);
    assert!(HostQuantMatrix::nvfp4(4, 32, 7, &data[..15], &scales).is_err());
    assert!(HostQuantMatrix::nvfp4(4, 32, 7, &data, &scales[..11]).is_err());
    let mut bad_global = scales.clone();
    let tail = bad_global.len() - 4;
    bad_global[tail..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(HostQuantMatrix::nvfp4(4, 32, 7, &data, &bad_global).is_err());
    bad_global[tail..].copy_from_slice(&0.0f32.to_le_bytes());
    assert!(HostQuantMatrix::nvfp4(4, 32, 7, &data, &bad_global).is_err());
    assert!(HostQuantMatrix::native(HostQuantKind::Nvfp4, 4, 32, 0, &data).is_err());
}
