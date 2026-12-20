// SPDX-License-Identifier: Apache-2.0

mod expert_pool;

pub use expert_pool::{
    ExpertPool, ExpertPoolLayout, ExpertUpload, HostQuantKind, HostQuantMatrix,
    MoeForwardCachedArgs, MoeRouteArgs, TopkArgs,
};

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;

use kestrel_backend_abi::{
    KESTREL_ATTENTION_FLAG_CAUSAL, KESTREL_MOE_FLAG_NORM_TOPK_PROB, KESTREL_ROPE_FLAG_INTERLEAVED,
    KestrelAddArgs, KestrelArgmaxArgs, KestrelAttentionArgs, KestrelEmbeddingArgs, KestrelGemmArgs,
    KestrelKvWriteArgs, KestrelMoeForwardArgs, KestrelPreparedWeight, KestrelRmsNormArgs,
    KestrelRopeArgs, KestrelSampleArgs, KestrelSigmoidMulArgs, KestrelSiluMulArgs,
};

use crate::error::BackendError;
use crate::ffi::{check_status, require_fn, require_optional_fn};
use crate::handles::{
    Buffer, Context, Event, HostBuffer, PreparedWeight, Stream, ensure_same_context,
};
use crate::view::{TensorView, WeightView, raw_optional};

#[derive(Debug)]
pub struct EmbeddingArgs<'a> {
    pub weight: &'a PreparedWeight,
    pub token_ids: TensorView<'a>,
    pub out: TensorView<'a>,
}

#[derive(Debug)]
pub struct RmsNormArgs<'a> {
    pub input: TensorView<'a>,
    pub weight: TensorView<'a>,
    pub out: TensorView<'a>,
    pub eps: f32,
}

#[derive(Debug)]
pub struct AddArgs<'a> {
    pub a: TensorView<'a>,
    pub b: TensorView<'a>,
    pub out: TensorView<'a>,
}

#[derive(Debug)]
pub struct SiluAndMulArgs<'a> {
    pub input: TensorView<'a>,
    pub out: TensorView<'a>,
}

#[derive(Debug)]
pub struct RopeArgs<'a> {
    pub q: TensorView<'a>,
    pub k: Option<TensorView<'a>>,
    pub positions: TensorView<'a>,
    pub cos_sin_cache: TensorView<'a>,
    pub rotary_dim: u32,
    pub interleaved: bool,
}

#[derive(Debug)]
pub struct KvCacheWriteArgs<'a> {
    pub k_cache: TensorView<'a>,
    pub v_cache: TensorView<'a>,
    pub k: TensorView<'a>,
    pub v: TensorView<'a>,
    pub slot_mapping: TensorView<'a>,
}

#[derive(Debug)]
pub struct PagedAttentionArgs<'a> {
    pub q: TensorView<'a>,
    pub k_cache: TensorView<'a>,
    pub v_cache: TensorView<'a>,
    pub out: TensorView<'a>,
    pub block_table: TensorView<'a>,
    pub seq_lens: TensorView<'a>,
    pub query_lens: Option<TensorView<'a>>,
    pub softmax_scale: f32,
    pub sliding_window: i32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub causal: bool,
}

#[derive(Debug)]
pub struct GemmArgs<'a> {
    pub a: TensorView<'a>,
    pub weight: &'a PreparedWeight,
    pub c: TensorView<'a>,
    pub bias: Option<TensorView<'a>>,
    pub alpha: f32,
    pub beta: f32,
}

#[derive(Debug)]
pub struct ArgmaxArgs<'a> {
    pub logits: TensorView<'a>,
    pub out_indices: TensorView<'a>,
    pub out_values: Option<TensorView<'a>>,
}

#[derive(Debug)]
pub struct SampleArgs<'a> {
    pub logits: TensorView<'a>,
    pub out_tokens: TensorView<'a>,
    pub temperatures: &'a [f32],
    pub top_p: &'a [f32],
    pub top_k: &'a [u32],
    pub seeds: &'a [u64],
    pub min_p: &'a [f32],
}

#[derive(Debug)]
pub struct SigmoidMulArgs<'a> {
    pub value: TensorView<'a>,
    pub gate: TensorView<'a>,
    pub out: TensorView<'a>,
}

#[derive(Debug)]
pub struct MoeForwardArgs<'a> {
    pub hidden: TensorView<'a>,
    pub out: TensorView<'a>,
    pub router_weight: &'a PreparedWeight,
    pub expert_gate_up: &'a [&'a PreparedWeight],
    pub expert_down: &'a [&'a PreparedWeight],
    pub shared_gate_up: Option<&'a PreparedWeight>,
    pub shared_down: Option<&'a PreparedWeight>,
    pub shared_gate_weight: Option<&'a PreparedWeight>,
    pub num_experts: u32,
    pub top_k: u32,
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
    pub hidden_size: u32,
    pub norm_topk_prob: bool,
}

impl Context {
    pub fn validate_stream(&self, stream: &Stream) -> Result<(), BackendError> {
        ensure_same_context(&self.inner, stream.context_inner(), "stream")
    }

    pub fn validate_buffer(&self, buffer: &Buffer) -> Result<(), BackendError> {
        ensure_same_context(&self.inner, buffer.context_inner(), "buffer")
    }

    pub fn validate_view(&self, view: &TensorView<'_>) -> Result<(), BackendError> {
        ensure_same_context(&self.inner, view.buffer().context_inner(), "tensor view")
    }

    pub fn validate_optional_view(
        &self,
        view: Option<&TensorView<'_>>,
    ) -> Result<(), BackendError> {
        match view {
            Some(view) => self.validate_view(view),
            None => Ok(()),
        }
    }

    pub fn validate_prepared_weight(&self, weight: &PreparedWeight) -> Result<(), BackendError> {
        ensure_same_context(&self.inner, weight.context_inner(), "prepared weight")
    }

    pub fn alloc_buffer(&self, bytes: u64) -> Result<Buffer, BackendError> {
        let call = require_fn(self.inner.api().buffer_alloc, "buffer_alloc")?;
        let mut raw = null_mut();
        // SAFETY: the context is live and raw is a valid out pointer.
        let status = unsafe { call(self.inner.raw(), bytes, &mut raw) };
        check_status("buffer_alloc", status)?;
        if raw.is_null() {
            return Err(BackendError::abi("buffer_alloc returned a null buffer"));
        }
        Ok(Buffer::new(Arc::clone(&self.inner), raw, bytes))
    }

    pub fn alloc_pinned_host(&self, bytes: u64) -> Result<HostBuffer, BackendError> {
        let len = usize::try_from(bytes)
            .ok()
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| {
                BackendError::invalid_argument(format!(
                    "pinned host allocation of {bytes} bytes exceeds the host slice limit"
                ))
            })?;
        let call = require_fn(self.inner.api().pinned_host_alloc, "pinned_host_alloc")?;
        let mut raw = null_mut();
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: the context is live and both out pointers are valid locals.
        let status = unsafe { call(self.inner.raw(), bytes, &mut raw, &mut ptr) };
        check_status("pinned_host_alloc", status)?;
        if raw.is_null() || ptr.is_null() {
            if !raw.is_null()
                && let Some(free) = self.inner.api().pinned_host_free
            {
                // SAFETY: raw was just allocated and is not retained on this error path.
                let _ = unsafe { free(raw) };
            }
            return Err(BackendError::abi(
                "pinned_host_alloc returned a null buffer or pointer",
            ));
        }
        Ok(HostBuffer::new(
            Arc::clone(&self.inner),
            raw,
            ptr.cast::<u8>(),
            len,
        ))
    }

    pub fn create_stream(&self) -> Result<Stream, BackendError> {
        let call = require_fn(self.inner.api().stream_create, "stream_create")?;
        let mut raw = null_mut();
        // SAFETY: the context is live and raw is a valid out pointer.
        let status = unsafe { call(self.inner.raw(), &mut raw) };
        check_status("stream_create", status)?;
        if raw.is_null() {
            return Err(BackendError::abi("stream_create returned a null stream"));
        }
        Ok(Stream::new(Arc::clone(&self.inner), raw))
    }

    pub fn create_event(&self) -> Result<Event, BackendError> {
        let call = require_fn(self.inner.api().event_create, "event_create")?;
        let mut raw = null_mut();
        // SAFETY: the context is live and raw is a valid out pointer.
        let status = unsafe { call(self.inner.raw(), &mut raw) };
        check_status("event_create", status)?;
        if raw.is_null() {
            return Err(BackendError::abi("event_create returned a null event"));
        }
        Ok(Event::new(Arc::clone(&self.inner), raw))
    }

    pub fn prepare_weight(&self, weight: &WeightView<'_>) -> Result<PreparedWeight, BackendError> {
        weight.ensure_context(&self.inner)?;
        let raw_weight = weight.raw();
        let call = require_fn(self.inner.api().prepare_weight, "prepare_weight")?;
        let mut raw = null_mut();
        // SAFETY: the context is live, raw_weight is a fully initialized view, raw is an out ptr.
        let status = unsafe { call(self.inner.raw(), &raw_weight, &mut raw) };
        check_status("prepare_weight", status)?;
        if raw.is_null() {
            return Err(BackendError::abi(
                "prepare_weight returned a null prepared weight",
            ));
        }
        Ok(PreparedWeight::new_with_shape(
            Arc::clone(&self.inner),
            raw,
            weight.shape(),
        ))
    }

    pub fn copy_h2d(
        &self,
        stream: &Stream,
        src: &[u8],
        dst: &Buffer,
        dst_offset: u64,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_buffer(dst)?;
        let bytes = usize_to_u64(src.len(), "copy_h2d source")?;
        check_buffer_range(dst_offset, bytes, dst.len(), "copy_h2d")?;
        let call = require_fn(self.inner.api().copy_h2d, "copy_h2d")?;
        // SAFETY: stream/dst are live same-context handles; src is valid for `bytes` reads.
        let status = unsafe {
            call(
                stream.raw(),
                src.as_ptr().cast::<c_void>(),
                dst.raw(),
                dst_offset,
                bytes,
            )
        };
        check_status("copy_h2d", status)
    }

    pub fn copy_d2h(
        &self,
        stream: &Stream,
        src: &Buffer,
        src_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_buffer(src)?;
        let bytes = usize_to_u64(dst.len(), "copy_d2h destination")?;
        check_buffer_range(src_offset, bytes, src.len(), "copy_d2h")?;
        let call = require_fn(self.inner.api().copy_d2h, "copy_d2h")?;
        // SAFETY: stream/src are live same-context handles; dst is valid for `bytes` writes.
        let status = unsafe {
            call(
                stream.raw(),
                src.raw(),
                src_offset,
                dst.as_mut_ptr().cast::<c_void>(),
                bytes,
            )
        };
        check_status("copy_d2h", status)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Keep operation parameters in backend contract order"
    )]
    pub fn copy_d2d(
        &self,
        stream: &Stream,
        dst: &Buffer,
        dst_offset: u64,
        src: &Buffer,
        src_offset: u64,
        bytes: u64,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_buffer(dst)?;
        self.validate_buffer(src)?;
        check_buffer_range(dst_offset, bytes, dst.len(), "copy_d2d destination")?;
        check_buffer_range(src_offset, bytes, src.len(), "copy_d2d source")?;
        let call = require_fn(self.inner.api().copy_d2d, "copy_d2d")?;
        // SAFETY: stream, dst, and src are live same-context handles with validated ranges.
        let status = unsafe {
            call(
                stream.raw(),
                dst.raw(),
                dst_offset,
                src.raw(),
                src_offset,
                bytes,
            )
        };
        check_status("copy_d2d", status)
    }

    pub fn memset_bytes(
        &self,
        stream: &Stream,
        dst: &Buffer,
        dst_offset: u64,
        value: u8,
        bytes: u64,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_buffer(dst)?;
        check_buffer_range(dst_offset, bytes, dst.len(), "memset_bytes")?;
        let call = require_fn(self.inner.api().memset_bytes, "memset_bytes")?;
        // SAFETY: stream and dst are live same-context handles with a validated range.
        let status = unsafe { call(stream.raw(), dst.raw(), dst_offset, u32::from(value), bytes) };
        check_status("memset_bytes", status)
    }

    pub fn embedding_lookup(
        &self,
        stream: &Stream,
        args: &EmbeddingArgs<'_>,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_prepared_weight(args.weight)?;
        self.validate_view(&args.token_ids)?;
        self.validate_view(&args.out)?;
        let mut raw = KestrelEmbeddingArgs::new();
        raw.weight = args.weight.raw();
        raw.token_ids = args.token_ids.raw();
        raw.out = args.out.raw();
        let call = require_fn(self.inner.api().embedding_lookup, "embedding_lookup")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("embedding_lookup", status)
    }

    pub fn rms_norm(&self, stream: &Stream, args: &RmsNormArgs<'_>) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.input)?;
        self.validate_view(&args.weight)?;
        self.validate_view(&args.out)?;
        let mut raw = KestrelRmsNormArgs::new();
        raw.input = args.input.raw();
        raw.weight = args.weight.raw();
        raw.out = args.out.raw();
        raw.eps = args.eps;
        let call = require_fn(self.inner.api().rms_norm, "rms_norm")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("rms_norm", status)
    }

    pub fn add(&self, stream: &Stream, args: &AddArgs<'_>) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.a)?;
        self.validate_view(&args.b)?;
        self.validate_view(&args.out)?;
        let mut raw = KestrelAddArgs::new();
        raw.a = args.a.raw();
        raw.b = args.b.raw();
        raw.out = args.out.raw();
        let call = require_fn(self.inner.api().add, "add")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("add", status)
    }

    pub fn silu_and_mul(
        &self,
        stream: &Stream,
        args: &SiluAndMulArgs<'_>,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.input)?;
        self.validate_view(&args.out)?;
        let mut raw = KestrelSiluMulArgs::new();
        raw.input = args.input.raw();
        raw.out = args.out.raw();
        let call = require_fn(self.inner.api().silu_and_mul, "silu_and_mul")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("silu_and_mul", status)
    }

    pub fn rope(&self, stream: &Stream, args: &RopeArgs<'_>) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.q)?;
        self.validate_optional_view(args.k.as_ref())?;
        self.validate_view(&args.positions)?;
        self.validate_view(&args.cos_sin_cache)?;
        let mut raw = KestrelRopeArgs::new();
        raw.q = args.q.raw();
        raw.k = raw_optional(args.k.as_ref());
        raw.positions = args.positions.raw();
        raw.cos_sin_cache = args.cos_sin_cache.raw();
        raw.rotary_dim = args.rotary_dim;
        raw.flags = if args.interleaved {
            KESTREL_ROPE_FLAG_INTERLEAVED
        } else {
            0
        };
        let call = require_fn(self.inner.api().rope, "rope")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("rope", status)
    }

    pub fn kv_cache_write(
        &self,
        stream: &Stream,
        args: &KvCacheWriteArgs<'_>,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.k_cache)?;
        self.validate_view(&args.v_cache)?;
        self.validate_view(&args.k)?;
        self.validate_view(&args.v)?;
        self.validate_view(&args.slot_mapping)?;
        let mut raw = KestrelKvWriteArgs::new();
        raw.k_cache = args.k_cache.raw();
        raw.v_cache = args.v_cache.raw();
        raw.k = args.k.raw();
        raw.v = args.v.raw();
        raw.slot_mapping = args.slot_mapping.raw();
        let call = require_fn(self.inner.api().kv_cache_write, "kv_cache_write")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("kv_cache_write", status)
    }

    pub fn paged_attention_prefill(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        let raw = self.prepare_attention_args(stream, args)?;
        let call = require_fn(
            self.inner.api().paged_attention_prefill,
            "paged_attention_prefill",
        )?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("paged_attention_prefill", status)
    }

    pub fn paged_attention_decode(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        let raw = self.prepare_attention_args(stream, args)?;
        let call = require_fn(
            self.inner.api().paged_attention_decode,
            "paged_attention_decode",
        )?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("paged_attention_decode", status)
    }

    pub fn gemm(&self, stream: &Stream, args: &GemmArgs<'_>) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_prepared_weight(args.weight)?;
        self.validate_view(&args.a)?;
        self.validate_view(&args.c)?;
        self.validate_optional_view(args.bias.as_ref())?;
        let mut raw = KestrelGemmArgs::new();
        raw.a = args.a.raw();
        raw.weight = args.weight.raw();
        raw.c = args.c.raw();
        raw.bias = raw_optional(args.bias.as_ref());
        raw.alpha = args.alpha;
        raw.beta = args.beta;
        let call = require_fn(self.inner.api().gemm, "gemm")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("gemm", status)
    }

    pub fn argmax(&self, stream: &Stream, args: &ArgmaxArgs<'_>) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.logits)?;
        self.validate_view(&args.out_indices)?;
        self.validate_optional_view(args.out_values.as_ref())?;
        let mut raw = KestrelArgmaxArgs::new();
        raw.logits = args.logits.raw();
        raw.out_indices = args.out_indices.raw();
        raw.out_values = raw_optional(args.out_values.as_ref());
        let call = require_fn(self.inner.api().argmax, "argmax")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("argmax", status)
    }

    pub fn sample(&self, stream: &Stream, args: &SampleArgs<'_>) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.logits)?;
        self.validate_view(&args.out_tokens)?;
        if args.logits.rank() != 2 {
            return Err(BackendError::invalid_argument(format!(
                "sample logits must have rank 2, got {}",
                args.logits.rank()
            )));
        }
        if args.out_tokens.rank() != 1 {
            return Err(BackendError::invalid_argument(format!(
                "sample out_tokens must have rank 1, got {}",
                args.out_tokens.rank()
            )));
        }
        let rows = args.logits.shape()[0];
        if args.out_tokens.shape()[0] != rows {
            return Err(BackendError::invalid_argument(format!(
                "sample out_tokens rows {} do not match logits rows {rows}",
                args.out_tokens.shape()[0]
            )));
        }
        let rows_u32 = u32::try_from(rows).map_err(|_| {
            BackendError::invalid_argument(format!("sample row count {rows} exceeds u32"))
        })?;
        let rows_usize = usize::try_from(rows).map_err(|_| {
            BackendError::invalid_argument(format!("sample row count {rows} exceeds host usize"))
        })?;
        if args.temperatures.len() != rows_usize
            || args.top_p.len() != rows_usize
            || args.top_k.len() != rows_usize
            || args.seeds.len() != rows_usize
            || args.min_p.len() != rows_usize
        {
            return Err(BackendError::invalid_argument(format!(
                "sample host arrays must each have {rows} elements"
            )));
        }
        let mut raw = KestrelSampleArgs::new();
        raw.logits = args.logits.raw();
        raw.out_tokens = args.out_tokens.raw();
        raw.temperatures = args.temperatures.as_ptr();
        raw.top_p = args.top_p.as_ptr();
        raw.top_k = args.top_k.as_ptr();
        raw.seeds = args.seeds.as_ptr();
        raw.num_rows = rows_u32;
        raw.min_p = args.min_p.as_ptr();
        let call = require_fn(self.inner.api().sample, "sample")?;
        // SAFETY: all handles are live and belong to this context; host arrays have rows entries.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("sample", status)
    }

    pub fn sigmoid_mul(
        &self,
        stream: &Stream,
        args: &SigmoidMulArgs<'_>,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.value)?;
        self.validate_view(&args.gate)?;
        self.validate_view(&args.out)?;
        let mut raw = KestrelSigmoidMulArgs::new();
        raw.value = args.value.raw();
        raw.gate = args.gate.raw();
        raw.out = args.out.raw();
        let call = require_optional_fn(self.inner.api().sigmoid_mul, "sigmoid_mul")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("sigmoid_mul", status)
    }

    pub fn moe_forward(
        &self,
        stream: &Stream,
        args: &MoeForwardArgs<'_>,
    ) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.hidden)?;
        self.validate_view(&args.out)?;
        self.validate_prepared_weight(args.router_weight)?;
        validate_expert_count(
            args.expert_gate_up.len(),
            args.num_experts,
            "expert_gate_up",
        )?;
        validate_expert_count(args.expert_down.len(), args.num_experts, "expert_down")?;
        if args.shared_gate_up.is_some() != args.shared_down.is_some() {
            return Err(BackendError::invalid_argument(
                "moe_forward shared_gate_up and shared_down must both be present or both absent",
            ));
        }
        if args.shared_gate_weight.is_some() && args.shared_gate_up.is_none() {
            return Err(BackendError::invalid_argument(
                "moe_forward shared_gate_weight requires shared_gate_up and shared_down",
            ));
        }
        validate_optional_weight(self, args.shared_gate_up)?;
        validate_optional_weight(self, args.shared_down)?;
        validate_optional_weight(self, args.shared_gate_weight)?;
        let gate_up_ptrs = expert_pointers(self, args.expert_gate_up)?;
        let down_ptrs = expert_pointers(self, args.expert_down)?;
        let mut raw = KestrelMoeForwardArgs::new();
        raw.hidden = args.hidden.raw();
        raw.out = args.out.raw();
        raw.router_weight = args.router_weight.raw();
        raw.expert_gate_up = slice_pointer(&gate_up_ptrs);
        raw.expert_down = slice_pointer(&down_ptrs);
        raw.shared_gate_up = raw_optional_weight(args.shared_gate_up);
        raw.shared_down = raw_optional_weight(args.shared_down);
        raw.shared_gate_weight = raw_optional_weight(args.shared_gate_weight);
        raw.num_experts = args.num_experts;
        raw.top_k = args.top_k;
        raw.moe_intermediate_size = args.moe_intermediate_size;
        raw.shared_intermediate_size = args.shared_intermediate_size;
        raw.hidden_size = args.hidden_size;
        raw.flags = if args.norm_topk_prob {
            KESTREL_MOE_FLAG_NORM_TOPK_PROB
        } else {
            0
        };
        let call = require_optional_fn(self.inner.api().moe_forward, "moe_forward")?;
        // SAFETY: all handles are live and belong to this context; raw is initialized on stack
        // and the expert pointer arrays remain alive for the duration of the call.
        let status = unsafe { call(self.inner.raw(), stream.raw(), &raw) };
        check_status("moe_forward", status)
    }

    fn prepare_attention_args(
        &self,
        stream: &Stream,
        args: &PagedAttentionArgs<'_>,
    ) -> Result<KestrelAttentionArgs, BackendError> {
        self.validate_stream(stream)?;
        self.validate_view(&args.q)?;
        self.validate_view(&args.k_cache)?;
        self.validate_view(&args.v_cache)?;
        self.validate_view(&args.out)?;
        self.validate_view(&args.block_table)?;
        self.validate_view(&args.seq_lens)?;
        self.validate_optional_view(args.query_lens.as_ref())?;
        let mut raw = KestrelAttentionArgs::new();
        raw.q = args.q.raw();
        raw.k_cache = args.k_cache.raw();
        raw.v_cache = args.v_cache.raw();
        raw.out = args.out.raw();
        raw.block_table = args.block_table.raw();
        raw.seq_lens = args.seq_lens.raw();
        raw.query_lens = raw_optional(args.query_lens.as_ref());
        raw.softmax_scale = args.softmax_scale;
        raw.sliding_window = args.sliding_window;
        raw.num_q_heads = args.num_q_heads;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        raw.block_size = args.block_size;
        raw.flags = if args.causal {
            KESTREL_ATTENTION_FLAG_CAUSAL
        } else {
            0
        };
        Ok(raw)
    }
}

fn validate_optional_weight(
    context: &Context,
    weight: Option<&PreparedWeight>,
) -> Result<(), BackendError> {
    match weight {
        Some(weight) => context.validate_prepared_weight(weight),
        None => Ok(()),
    }
}

fn validate_expert_count(count: usize, num_experts: u32, which: &str) -> Result<(), BackendError> {
    let count_u32 = u32::try_from(count).map_err(|_| {
        BackendError::invalid_argument(format!(
            "moe_forward {which} has {count} entries, exceeding u32::MAX"
        ))
    })?;
    if count_u32 != num_experts {
        return Err(BackendError::invalid_argument(format!(
            "moe_forward {which} has {count} entries, expected num_experts {num_experts}"
        )));
    }
    Ok(())
}

fn expert_pointers(
    context: &Context,
    weights: &[&PreparedWeight],
) -> Result<Vec<*mut KestrelPreparedWeight>, BackendError> {
    let mut pointers = Vec::with_capacity(weights.len());
    for &weight in weights {
        context.validate_prepared_weight(weight)?;
        pointers.push(weight.raw());
    }
    Ok(pointers)
}

fn slice_pointer(pointers: &[*mut KestrelPreparedWeight]) -> *const *mut KestrelPreparedWeight {
    if pointers.is_empty() {
        std::ptr::null()
    } else {
        pointers.as_ptr()
    }
}

fn raw_optional_weight(weight: Option<&PreparedWeight>) -> *mut KestrelPreparedWeight {
    match weight {
        Some(weight) => weight.raw(),
        None => std::ptr::null_mut(),
    }
}

fn check_buffer_range(
    offset: u64,
    bytes: u64,
    buffer_len: u64,
    operation: &str,
) -> Result<(), BackendError> {
    let end = offset.checked_add(bytes).ok_or_else(|| {
        BackendError::invalid_argument(format!("{operation} byte range overflows u64"))
    })?;
    if end > buffer_len {
        return Err(BackendError::invalid_argument(format!(
            "{operation} byte range {offset}..{end} exceeds buffer length {buffer_len}"
        )));
    }
    Ok(())
}

fn usize_to_u64(value: usize, what: &str) -> Result<u64, BackendError> {
    u64::try_from(value)
        .map_err(|_| BackendError::invalid_argument(format!("{what} length exceeds u64")))
}

#[cfg(test)]
mod tests;
