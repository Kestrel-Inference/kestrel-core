// SPDX-License-Identifier: Apache-2.0

mod quant_kind;
mod validate;

pub use quant_kind::HostQuantKind;

use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;

use kestrel_backend_abi::{
    KESTREL_DTYPE_UINT32, KESTREL_MOE_FLAG_NORM_TOPK_PROB, KestrelExpertPool, KestrelExpertUpload,
    KestrelHostQuantMatrix, KestrelMoeForwardCachedArgs, KestrelMoeRouteArgs, KestrelTopkArgs,
};

use crate::error::BackendError;
use crate::ffi::{check_status, require_optional_fn};
use crate::handles::{Context, PreparedWeight, Stream, ensure_same_context};
use crate::inner::ContextInner;
use crate::view::{TensorView, raw_optional};
use validate::{
    raw_optional_weight, require_dtype, require_rank, require_shape, validate_compute_dtype,
    validate_expert_pool_layout, validate_geometry, validate_host_matrix, validate_optional_weight,
    validate_pool_matches, validate_selection_views,
};

/// Host descriptor for one canonical quantized expert matrix (ABI v1.5).
#[derive(Debug, Clone, Copy)]
pub struct HostQuantMatrix<'a> {
    pub kind: HostQuantKind,
    pub rows: u32,
    pub cols: u32,
    pub cache_key: u64,
    pub data: &'a [u8],
    pub scales: &'a [u8],
}

impl<'a> HostQuantMatrix<'a> {
    /// Builds a native GGUF/MX block host descriptor with empty scales.
    ///
    /// Validates the kind, positive dimensions, block alignment and exact raw
    /// block byte length.
    pub fn native(
        kind: HostQuantKind,
        rows: u32,
        cols: u32,
        cache_key: u64,
        data: &'a [u8],
    ) -> Result<Self, BackendError> {
        if !kind.is_native() {
            return Err(BackendError::invalid_argument(format!(
                "HostQuantMatrix::native requires a native GGUF/MX kind, got {kind:?}"
            )));
        }
        let (expected_data, expected_scales) = kind.expected_bytes(rows, cols)?;
        debug_assert_eq!(expected_scales, 0);
        let data_bytes = u64::try_from(data.len()).map_err(|_| {
            BackendError::invalid_argument("native host matrix data length exceeds u64")
        })?;
        if data_bytes != expected_data {
            return Err(BackendError::invalid_argument(format!(
                "{kind:?} host matrix data has {data_bytes} bytes, expected {expected_data}"
            )));
        }
        Ok(HostQuantMatrix {
            kind,
            rows,
            cols,
            cache_key,
            data,
            scales: &[],
        })
    }

    /// Builds a canonical NVFP4 host descriptor. `scales` must contain
    /// `rows * (cols / 16)` E4M3 bytes followed by the trailing little-endian
    /// F32 effective global scale.
    pub fn nvfp4(
        rows: u32,
        cols: u32,
        cache_key: u64,
        data: &'a [u8],
        scales: &'a [u8],
    ) -> Result<Self, BackendError> {
        let kind = HostQuantKind::Nvfp4;
        let (expected_data, expected_scales) = kind.expected_bytes(rows, cols)?;
        let data_bytes = u64::try_from(data.len()).map_err(|_| {
            BackendError::invalid_argument("NVFP4 host matrix data length exceeds u64")
        })?;
        let scale_bytes = u64::try_from(scales.len()).map_err(|_| {
            BackendError::invalid_argument("NVFP4 host matrix scales length exceeds u64")
        })?;
        if data_bytes != expected_data {
            return Err(BackendError::invalid_argument(format!(
                "NVFP4 host matrix data has {data_bytes} bytes, expected {expected_data}"
            )));
        }
        if scale_bytes != expected_scales {
            return Err(BackendError::invalid_argument(format!(
                "NVFP4 host matrix scales have {scale_bytes} bytes, expected {expected_scales}"
            )));
        }
        validate::validate_nvfp4_host_scales(scales)?;
        Ok(HostQuantMatrix {
            kind,
            rows,
            cols,
            cache_key,
            data,
            scales,
        })
    }

    pub(crate) fn raw(&self) -> KestrelHostQuantMatrix {
        KestrelHostQuantMatrix {
            struct_size: kestrel_backend_abi::abi_size::<KestrelHostQuantMatrix>(),
            quant_kind: self.kind.abi_quant_kind(),
            rows: self.rows,
            cols: self.cols,
            group_size: self.kind.group_size(),
            reserved0: 0,
            cache_key: self.cache_key,
            data: self.data.as_ptr().cast::<c_void>(),
            scales: if self.scales.is_empty() {
                std::ptr::null()
            } else {
                self.scales.as_ptr().cast::<c_void>()
            },
            data_bytes: self.data.len() as u64,
            scales_bytes: self.scales.len() as u64,
        }
    }
}

/// One entry for a batched expert-pool upload: `slot` plus the gate_up and
/// down host quantized matrices (ABI v1).
#[derive(Debug, Clone, Copy)]
pub struct ExpertUpload<'a> {
    pub slot: u32,
    pub gate_up: HostQuantMatrix<'a>,
    pub down: HostQuantMatrix<'a>,
}

/// Fixed pool geometry and canonical quant kind used by `expert_pool_create`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertPoolLayout {
    pub gate_up_rows: u32,
    pub gate_up_cols: u32,
    pub down_rows: u32,
    pub down_cols: u32,
    pub quant_kind: HostQuantKind,
}

/// RAII owning handle to a plugin expert pool (ABI v1.5).
#[derive(Debug)]
pub struct ExpertPool {
    context: Context,
    raw: *mut KestrelExpertPool,
    layout: ExpertPoolLayout,
    max_slots: u32,
}

impl ExpertPool {
    pub(crate) fn new(
        context: Context,
        raw: *mut KestrelExpertPool,
        layout: ExpertPoolLayout,
        max_slots: u32,
    ) -> Self {
        Self {
            context,
            raw,
            layout,
            max_slots,
        }
    }

    /// Raw pool handle valid while `self` and its context are alive.
    pub fn raw_handle(&self) -> *mut KestrelExpertPool {
        self.raw
    }

    pub(crate) fn context_inner(&self) -> &Arc<ContextInner> {
        &self.context.inner
    }

    pub fn max_slots(&self) -> u32 {
        self.max_slots
    }

    pub fn layout(&self) -> ExpertPoolLayout {
        self.layout
    }

    pub fn context(&self) -> &Context {
        &self.context
    }

    /// Uploads one expert's canonical quantized gate_up and down matrices into
    /// `slot`.
    pub fn upload(
        &self,
        stream: &Stream,
        slot: u32,
        gate_up: &HostQuantMatrix<'_>,
        down: &HostQuantMatrix<'_>,
    ) -> Result<(), BackendError> {
        ensure_same_context(&self.context.inner, stream.context_inner(), "stream")?;
        if slot >= self.max_slots {
            return Err(BackendError::invalid_argument(format!(
                "expert_pool_upload slot {slot} is out of range for max_slots {}",
                self.max_slots
            )));
        }
        validate_host_matrix(
            "expert_pool_upload",
            "gate_up",
            gate_up,
            self.layout.gate_up_rows,
            self.layout.gate_up_cols,
            self.layout.quant_kind,
        )?;
        validate_host_matrix(
            "expert_pool_upload",
            "down",
            down,
            self.layout.down_rows,
            self.layout.down_cols,
            self.layout.quant_kind,
        )?;
        let call = require_optional_fn(
            self.context.inner.api().expert_pool_upload,
            "expert_pool_upload",
        )?;
        let gate_up_raw = gate_up.raw();
        let down_raw = down.raw();
        // SAFETY: the context, stream, and pool are live and belong to the same
        // context; descriptors are initialized locals valid for the call.
        let status = unsafe {
            call(
                self.context.inner.raw(),
                stream.raw(),
                self.raw,
                slot,
                &gate_up_raw,
                &down_raw,
            )
        };
        check_status("expert_pool_upload", status)
    }

    /// Uploads a batch of experts into distinct slots with one optional
    /// `expert_pool_upload_batch` ABI call. An empty batch succeeds without
    /// invoking the plugin after the stream context ownership check.
    pub fn upload_batch(
        &self,
        stream: &Stream,
        uploads: &[ExpertUpload<'_>],
    ) -> Result<(), BackendError> {
        ensure_same_context(&self.context.inner, stream.context_inner(), "stream")?;
        if uploads.is_empty() {
            return Ok(());
        }
        let mut seen_slots = HashSet::with_capacity(uploads.len());
        let mut raw_uploads = Vec::with_capacity(uploads.len());
        for upload in uploads {
            if upload.slot >= self.max_slots {
                return Err(BackendError::invalid_argument(format!(
                    "expert_pool_upload_batch slot {} is out of range for max_slots {}",
                    upload.slot, self.max_slots
                )));
            }
            if !seen_slots.insert(upload.slot) {
                return Err(BackendError::invalid_argument(format!(
                    "expert_pool_upload_batch contains duplicate slot {}",
                    upload.slot
                )));
            }
            validate_host_matrix(
                "expert_pool_upload_batch",
                "gate_up",
                &upload.gate_up,
                self.layout.gate_up_rows,
                self.layout.gate_up_cols,
                self.layout.quant_kind,
            )?;
            validate_host_matrix(
                "expert_pool_upload_batch",
                "down",
                &upload.down,
                self.layout.down_rows,
                self.layout.down_cols,
                self.layout.quant_kind,
            )?;
            let mut raw = KestrelExpertUpload::new();
            raw.slot = upload.slot;
            raw.gate_up = upload.gate_up.raw();
            raw.down = upload.down.raw();
            raw_uploads.push(raw);
        }
        let count = u64::try_from(raw_uploads.len()).map_err(|_| {
            BackendError::invalid_argument("expert_pool_upload_batch count exceeds u64")
        })?;
        let call = require_optional_fn(
            self.context.inner.api().expert_pool_upload_batch,
            "expert_pool_upload_batch",
        )?;
        // SAFETY: the context, stream, and pool are live and belong to the same
        // context; raw_uploads is initialized and valid for the call duration.
        let status = unsafe {
            call(
                self.context.inner.raw(),
                stream.raw(),
                self.raw,
                raw_uploads.as_ptr(),
                count,
            )
        };
        check_status("expert_pool_upload_batch", status)
    }
}

impl Drop for ExpertPool {
    fn drop(&mut self) {
        if let Some(destroy) = self.context.inner.api().expert_pool_destroy
            && !self.raw.is_null()
        {
            // SAFETY: raw was returned by expert_pool_create on this context and
            // is destroyed once while the retained context Arc keeps it alive.
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

/// Safe mirror of `KestrelTopkArgs` (ABI v1): deterministic descending top-k
/// selection over logits rows.
#[derive(Debug)]
pub struct TopkArgs<'a> {
    pub logits: TensorView<'a>,
    pub out_indices: TensorView<'a>,
    pub out_values: Option<TensorView<'a>>,
    pub rows: u32,
    pub vocab: u32,
    pub k: u32,
}

/// Safe mirror of `KestrelMoeRouteArgs` (ABI v1.5): router softmax + top-k
/// selection over experts.
#[derive(Debug)]
pub struct MoeRouteArgs<'a> {
    pub hidden: TensorView<'a>,
    pub router_weight: &'a PreparedWeight,
    pub selected_idx: TensorView<'a>,
    pub selected_prob: TensorView<'a>,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub norm_topk_prob: bool,
}

/// Safe mirror of `KestrelMoeForwardCachedArgs` (ABI v1.5): shared expert plus
/// tiered/cached quantized expert slots.
#[derive(Debug)]
pub struct MoeForwardCachedArgs<'a> {
    pub hidden: TensorView<'a>,
    pub out: TensorView<'a>,
    pub selected_idx: TensorView<'a>,
    pub selected_prob: TensorView<'a>,
    pub expert_slots: TensorView<'a>,
    pub pool: &'a ExpertPool,
    pub shared_gate_up: Option<&'a PreparedWeight>,
    pub shared_down: Option<&'a PreparedWeight>,
    pub shared_gate_weight: Option<&'a PreparedWeight>,
    pub num_experts: u32,
    pub top_k: u32,
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
    pub hidden_size: u32,
}

impl MoeForwardCachedArgs<'_> {
    /// Validates the cached MoE argument geometry and converts it to the raw
    /// ABI struct used by `moe_forward_cached` and extension entry points.
    pub fn raw_for_extension(
        &self,
        context: &Context,
    ) -> Result<KestrelMoeForwardCachedArgs, BackendError> {
        for view in [
            &self.hidden,
            &self.out,
            &self.selected_idx,
            &self.selected_prob,
            &self.expert_slots,
        ] {
            context.validate_view(view)?;
        }
        if self.shared_gate_up.is_some() != self.shared_down.is_some() {
            return Err(BackendError::invalid_argument(
                "moe_forward_cached shared_gate_up and shared_down must both be present or both absent",
            ));
        }
        if self.shared_gate_weight.is_some() && self.shared_gate_up.is_none() {
            return Err(BackendError::invalid_argument(
                "moe_forward_cached shared_gate_weight requires shared_gate_up and shared_down",
            ));
        }
        validate_optional_weight(context, self.shared_gate_up)?;
        validate_optional_weight(context, self.shared_down)?;
        validate_optional_weight(context, self.shared_gate_weight)?;
        ensure_same_context(&context.inner, self.pool.context_inner(), "expert pool")?;
        validate_geometry(
            "moe_forward_cached",
            self.num_experts,
            self.top_k,
            self.hidden_size,
        )?;
        if self.moe_intermediate_size == 0 {
            return Err(BackendError::invalid_argument(
                "moe_forward_cached moe_intermediate_size must be positive",
            ));
        }
        if self.shared_gate_up.is_some() && self.shared_intermediate_size == 0 {
            return Err(BackendError::invalid_argument(
                "moe_forward_cached shared_intermediate_size must be positive when shared weights are present",
            ));
        }
        require_rank("moe_forward_cached", "hidden", &self.hidden, 2)?;
        validate_compute_dtype("moe_forward_cached", "hidden", &self.hidden)?;
        let tokens = self.hidden.shape()[0];
        require_shape(
            "moe_forward_cached",
            "hidden",
            &self.hidden,
            &[tokens, u64::from(self.hidden_size)],
        )?;
        require_rank("moe_forward_cached", "out", &self.out, 2)?;
        validate_compute_dtype("moe_forward_cached", "out", &self.out)?;
        if self.out.dtype() != self.hidden.dtype() {
            return Err(BackendError::invalid_argument(
                "moe_forward_cached hidden and out must have the same dtype",
            ));
        }
        require_shape(
            "moe_forward_cached",
            "out",
            &self.out,
            &[tokens, u64::from(self.hidden_size)],
        )?;
        if self.hidden.overlaps(&self.out) {
            return Err(BackendError::invalid_argument(
                "moe_forward_cached out must not alias hidden",
            ));
        }
        validate_selection_views(
            "moe_forward_cached",
            tokens,
            self.top_k,
            &self.selected_idx,
            &self.selected_prob,
        )?;
        require_rank("moe_forward_cached", "expert_slots", &self.expert_slots, 1)?;
        require_dtype(
            "moe_forward_cached",
            "expert_slots",
            &self.expert_slots,
            KESTREL_DTYPE_UINT32,
        )?;
        require_shape(
            "moe_forward_cached",
            "expert_slots",
            &self.expert_slots,
            &[u64::from(self.num_experts)],
        )?;
        validate_pool_matches(
            self.pool.layout(),
            self.moe_intermediate_size,
            self.hidden_size,
        )?;

        let mut raw = KestrelMoeForwardCachedArgs::new();
        raw.hidden = self.hidden.raw();
        raw.out = self.out.raw();
        raw.selected_idx = self.selected_idx.raw();
        raw.selected_prob = self.selected_prob.raw();
        raw.expert_slots = self.expert_slots.raw();
        raw.shared_gate_up = raw_optional_weight(self.shared_gate_up);
        raw.shared_down = raw_optional_weight(self.shared_down);
        raw.shared_gate_weight = raw_optional_weight(self.shared_gate_weight);
        raw.pool = self.pool.raw_handle();
        raw.num_experts = self.num_experts;
        raw.top_k = self.top_k;
        raw.moe_intermediate_size = self.moe_intermediate_size;
        raw.shared_intermediate_size = self.shared_intermediate_size;
        raw.hidden_size = self.hidden_size;
        Ok(raw)
    }
}

impl Context {
    pub fn create_expert_pool(
        &self,
        max_slots: u32,
        layout: ExpertPoolLayout,
    ) -> Result<ExpertPool, BackendError> {
        validate_expert_pool_layout(layout)?;
        let call = require_optional_fn(self.inner.api().expert_pool_create, "expert_pool_create")?;
        let mut raw: *mut KestrelExpertPool = null_mut();
        // SAFETY: the context is live and raw is a valid out pointer.
        let status = unsafe {
            call(
                self.inner.raw(),
                max_slots,
                layout.gate_up_rows,
                layout.gate_up_cols,
                layout.down_rows,
                layout.down_cols,
                layout.quant_kind.abi_quant_kind(),
                layout.quant_kind.group_size(),
                &mut raw,
            )
        };
        check_status("expert_pool_create", status)?;
        if raw.is_null() {
            return Err(BackendError::abi(
                "expert_pool_create returned a null expert pool",
            ));
        }
        let context = Context {
            inner: Arc::clone(&self.inner),
        };
        Ok(ExpertPool::new(context, raw, layout, max_slots))
    }

    pub fn moe_route(&self, stream: &Stream, args: &MoeRouteArgs<'_>) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.hidden)?;
        self.validate_view(&args.selected_idx)?;
        self.validate_view(&args.selected_prob)?;
        self.validate_prepared_weight(args.router_weight)?;
        validate_geometry("moe_route", args.num_experts, args.top_k, args.hidden_size)?;
        require_rank("moe_route", "hidden", &args.hidden, 2)?;
        validate_compute_dtype("moe_route", "hidden", &args.hidden)?;
        let tokens = args.hidden.shape()[0];
        require_shape(
            "moe_route",
            "hidden",
            &args.hidden,
            &[tokens, u64::from(args.hidden_size)],
        )?;
        validate_selection_views(
            "moe_route",
            tokens,
            args.top_k,
            &args.selected_idx,
            &args.selected_prob,
        )?;
        if let Some(shape) = args.router_weight.shape() {
            let expected = [u64::from(args.num_experts), u64::from(args.hidden_size)];
            if *shape != expected {
                return Err(BackendError::invalid_argument(format!(
                    "moe_route router_weight must be rank 2 with shape [{}, {}], got [{}, {}]",
                    expected[0], expected[1], shape[0], shape[1]
                )));
            }
        }
        let mut raw = KestrelMoeRouteArgs::new();
        raw.hidden = args.hidden.raw();
        raw.router_weight = args.router_weight.raw();
        raw.selected_idx = args.selected_idx.raw();
        raw.selected_prob = args.selected_prob.raw();
        raw.num_experts = args.num_experts;
        raw.top_k = args.top_k;
        raw.hidden_size = args.hidden_size;
        raw.flags = if args.norm_topk_prob {
            KESTREL_MOE_FLAG_NORM_TOPK_PROB
        } else {
            0
        };
        let call = require_optional_fn(self.inner.api().moe_route, "moe_route")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("moe_route", status)
    }

    pub fn topk(&self, stream: &Stream, args: &TopkArgs<'_>) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.logits)?;
        self.validate_view(&args.out_indices)?;
        self.validate_optional_view(args.out_values.as_ref())?;
        let mut raw = KestrelTopkArgs::new();
        raw.logits = args.logits.raw();
        raw.out_indices = args.out_indices.raw();
        raw.out_values = raw_optional(args.out_values.as_ref());
        raw.rows = args.rows;
        raw.vocab = args.vocab;
        raw.k = args.k;
        let call = require_optional_fn(self.inner.api().topk, "topk")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("topk", status)
    }

    pub fn moe_forward_cached(
        &self,
        stream: &Stream,
        args: &MoeForwardCachedArgs<'_>,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        let raw = args.raw_for_extension(self)?;
        let call = require_optional_fn(self.inner.api().moe_forward_cached, "moe_forward_cached")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("moe_forward_cached", status)
    }
}

#[cfg(test)]
mod tests;
