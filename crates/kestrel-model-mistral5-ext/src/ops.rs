// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExpertPool, ExtensionTable, Plugin, PreparedWeight, Stream, TensorView,
    check_backend_status,
};
use kestrel_backend_abi::{KestrelTensorView, empty_tensor_view};

use crate::{
    KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE,
    KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER, KESTREL_MISTRAL5_EXT_NAME,
    KESTREL_MISTRAL5_EXT_V1_SIZE, KESTREL_MISTRAL5_EXT_VERSION,
    KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND, KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS,
    KestrelMistral5ClampedRelu2Args, KestrelMistral5DsaAttentionArgs,
    KestrelMistral5DsaIndexerArgs, KestrelMistral5ExtensionV1, KestrelMistral5GdpArgs,
    KestrelMistral5LatentMoeArgs, KestrelMistral5LatentMoeCachedArgs,
    KestrelMistral5LatentMoeRouteArgs, KestrelMistral5WideReadArgs, KestrelMistral5WideWriteArgs,
};

#[derive(Debug)]
pub struct WideReadArgs<'a> {
    pub streams: TensorView<'a>,
    pub read_logit: TensorView<'a>,
    pub norm_weight: TensorView<'a>,
    pub out: TensorView<'a>,
    pub num_streams: u32,
    pub hidden_size: u32,
    pub eps: f32,
}

#[derive(Debug)]
pub struct WideWriteArgs<'a> {
    pub streams: TensorView<'a>,
    pub update: TensorView<'a>,
    pub extra_update: Option<TensorView<'a>>,
    pub write_logit: TensorView<'a>,
    pub retention_logit: TensorView<'a>,
    pub out: TensorView<'a>,
    pub num_streams: u32,
    pub hidden_size: u32,
    pub max_forget: f32,
}

#[derive(Debug)]
pub struct ClampedRelu2Args<'a> {
    pub input: TensorView<'a>,
    pub out: TensorView<'a>,
    pub clamp_scale: f32,
}

#[derive(Debug)]
pub struct GdpArgs<'a> {
    pub q: TensorView<'a>,
    pub k: TensorView<'a>,
    pub v: TensorView<'a>,
    pub gate: TensorView<'a>,
    pub decay: TensorView<'a>,
    pub beta: TensorView<'a>,
    pub conv_weight: TensorView<'a>,
    pub dt_bias: TensorView<'a>,
    pub a_log: TensorView<'a>,
    pub norm_weight: TensorView<'a>,
    pub out: TensorView<'a>,
    pub conv_state: TensorView<'a>,
    pub ssm_state: TensorView<'a>,
    pub seq_slots: TensorView<'a>,
    pub query_lens: TensorView<'a>,
    pub decay_lower_bound: Option<f32>,
    pub rms_eps: f32,
    pub l2norm_eps: f32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub num_householder: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
}

#[derive(Debug)]
pub struct DsaIndexerArgs<'a> {
    pub hidden: TensorView<'a>,
    pub q_input_norm_weight: TensorView<'a>,
    pub q_input_norm_bias: TensorView<'a>,
    pub wq_b_weight: &'a PreparedWeight,
    pub wk_weight: &'a PreparedWeight,
    pub weights_proj_weight: &'a PreparedWeight,
    pub k_norm_weight: TensorView<'a>,
    pub k_norm_bias: TensorView<'a>,
    pub k_cache: TensorView<'a>,
    pub positions: TensorView<'a>,
    pub seq_slots: TensorView<'a>,
    pub query_lens: TensorView<'a>,
    pub selected_out: TensorView<'a>,
    pub norm_eps: f32,
    pub q_amax_floor: f32,
    pub k_amax_floor: f32,
    pub num_heads: u32,
    pub index_head_dim: u32,
    pub topk: u32,
    pub fp8_indexer: bool,
}

#[derive(Debug)]
pub struct DsaAttentionArgs<'a> {
    pub q: TensorView<'a>,
    pub k: TensorView<'a>,
    pub v: TensorView<'a>,
    pub k_cache: TensorView<'a>,
    pub v_cache: TensorView<'a>,
    pub positions: TensorView<'a>,
    pub seq_slots: TensorView<'a>,
    pub query_lens: TensorView<'a>,
    pub selected_indices: Option<TensorView<'a>>,
    pub out: TensorView<'a>,
    pub softmax_scale: f32,
    pub kv_cache_scale_floor: f32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub fp8_kv_cache: bool,
}

#[derive(Debug)]
pub struct LatentMoeArgs<'a> {
    pub ffn_input: TensorView<'a>,
    pub shortcut: TensorView<'a>,
    pub gate_weight: &'a PreparedWeight,
    pub router_bias: Option<TensorView<'a>>,
    pub routed_down_weight: &'a PreparedWeight,
    pub routed_norm_weight: TensorView<'a>,
    pub routed_up_weight: &'a PreparedWeight,
    pub expert_w1: &'a [&'a PreparedWeight],
    pub expert_w2: &'a [&'a PreparedWeight],
    pub shared_w1: &'a PreparedWeight,
    pub shared_w2: &'a PreparedWeight,
    pub out: TensorView<'a>,
    pub routed_scale: f32,
    pub clamp_scale: f32,
    pub eps: f32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub latent_size: u32,
    pub expert_hidden_size: u32,
    pub shared_hidden_size: u32,
    pub bias_on_logits: bool,
}

#[derive(Debug)]
pub struct LatentMoeRouteArgs<'a> {
    pub shortcut: TensorView<'a>,
    pub gate_weight: &'a PreparedWeight,
    pub router_bias: Option<TensorView<'a>>,
    pub selected_idx: TensorView<'a>,
    pub selected_weight: TensorView<'a>,
    pub routed_scale: f32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub bias_on_logits: bool,
}

#[derive(Debug)]
pub struct LatentMoeCachedArgs<'a> {
    pub ffn_input: TensorView<'a>,
    pub shortcut: TensorView<'a>,
    pub routed_down_weight: &'a PreparedWeight,
    pub routed_norm_weight: TensorView<'a>,
    pub routed_up_weight: &'a PreparedWeight,
    pub shared_w1: &'a PreparedWeight,
    pub shared_w2: &'a PreparedWeight,
    pub pool: &'a ExpertPool,
    pub expert_slots: TensorView<'a>,
    pub selected_idx: TensorView<'a>,
    pub selected_weight: TensorView<'a>,
    pub out: TensorView<'a>,
    pub clamp_scale: f32,
    pub eps: f32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub latent_size: u32,
    pub expert_hidden_size: u32,
    pub shared_hidden_size: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Mistral5Ops {
    table: KestrelMistral5ExtensionV1,
}

impl Mistral5Ops {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_MISTRAL5_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_MISTRAL5_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied =
            validate_and_copy_table(table.version(), table.raw_vtable_ptr(), table.vtable_size())?;
        Ok(Self { table: copied })
    }

    pub fn wide_read(
        &self,
        context: &Context,
        stream: &Stream,
        args: &WideReadArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.streams,
                &args.read_logit,
                &args.norm_weight,
                &args.out,
            ],
        )?;
        let mut raw = KestrelMistral5WideReadArgs::new();
        raw.streams = args.streams.raw_abi_view();
        raw.read_logit = args.read_logit.raw_abi_view();
        raw.norm_weight = args.norm_weight.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.num_streams = args.num_streams;
        raw.hidden_size = args.hidden_size;
        raw.eps = args.eps;
        let call = require_fn(self.table.wide_read, "wide_read")?;
        // SAFETY: context/stream and all tensor handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("wide_read", status)
    }

    pub fn wide_write(
        &self,
        context: &Context,
        stream: &Stream,
        args: &WideWriteArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.streams,
                &args.update,
                &args.write_logit,
                &args.retention_logit,
                &args.out,
            ],
        )?;
        if let Some(extra) = args.extra_update.as_ref() {
            context.validate_view(extra)?;
        }
        let mut raw = KestrelMistral5WideWriteArgs::new();
        raw.streams = args.streams.raw_abi_view();
        raw.update = args.update.raw_abi_view();
        raw.extra_update = raw_optional_view(args.extra_update.as_ref());
        raw.write_logit = args.write_logit.raw_abi_view();
        raw.retention_logit = args.retention_logit.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.num_streams = args.num_streams;
        raw.hidden_size = args.hidden_size;
        raw.max_forget = args.max_forget;
        let call = require_fn(self.table.wide_write, "wide_write")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("wide_write", status)
    }

    pub fn clamped_relu2(
        &self,
        context: &Context,
        stream: &Stream,
        args: &ClampedRelu2Args<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.input, &args.out])?;
        let mut raw = KestrelMistral5ClampedRelu2Args::new();
        raw.input = args.input.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.clamp_scale = args.clamp_scale;
        let call = require_fn(self.table.clamped_relu2, "clamped_relu2")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("clamped_relu2", status)
    }

    pub fn gdp(
        &self,
        context: &Context,
        stream: &Stream,
        args: &GdpArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.q,
                &args.k,
                &args.v,
                &args.gate,
                &args.decay,
                &args.beta,
                &args.conv_weight,
                &args.dt_bias,
                &args.a_log,
                &args.norm_weight,
                &args.out,
                &args.conv_state,
                &args.ssm_state,
                &args.seq_slots,
                &args.query_lens,
            ],
        )?;
        let mut raw = KestrelMistral5GdpArgs::new();
        raw.q = args.q.raw_abi_view();
        raw.k = args.k.raw_abi_view();
        raw.v = args.v.raw_abi_view();
        raw.gate = args.gate.raw_abi_view();
        raw.decay = args.decay.raw_abi_view();
        raw.beta = args.beta.raw_abi_view();
        raw.conv_weight = args.conv_weight.raw_abi_view();
        raw.dt_bias = args.dt_bias.raw_abi_view();
        raw.a_log = args.a_log.raw_abi_view();
        raw.norm_weight = args.norm_weight.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.conv_state = args.conv_state.raw_abi_view();
        raw.ssm_state = args.ssm_state.raw_abi_view();
        raw.seq_slots = args.seq_slots.raw_abi_view();
        raw.query_lens = args.query_lens.raw_abi_view();
        raw.decay_lower_bound = args.decay_lower_bound.unwrap_or(0.0);
        raw.rms_eps = args.rms_eps;
        raw.l2norm_eps = args.l2norm_eps;
        raw.num_k_heads = args.num_k_heads;
        raw.num_v_heads = args.num_v_heads;
        raw.num_householder = args.num_householder;
        raw.key_head_dim = args.key_head_dim;
        raw.value_head_dim = args.value_head_dim;
        raw.conv_kernel = args.conv_kernel;
        raw.flags = if args.decay_lower_bound.is_some() {
            KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND
        } else {
            0
        };
        let call = require_fn(self.table.gdp, "gdp")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("gdp", status)
    }

    pub fn dsa_indexer(
        &self,
        context: &Context,
        stream: &Stream,
        args: &DsaIndexerArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.hidden,
                &args.q_input_norm_weight,
                &args.q_input_norm_bias,
                &args.k_norm_weight,
                &args.k_norm_bias,
                &args.k_cache,
                &args.positions,
                &args.seq_slots,
                &args.query_lens,
                &args.selected_out,
            ],
        )?;
        context.validate_prepared_weight(args.wq_b_weight)?;
        context.validate_prepared_weight(args.wk_weight)?;
        context.validate_prepared_weight(args.weights_proj_weight)?;
        let mut raw = KestrelMistral5DsaIndexerArgs::new();
        raw.hidden = args.hidden.raw_abi_view();
        raw.q_input_norm_weight = args.q_input_norm_weight.raw_abi_view();
        raw.q_input_norm_bias = args.q_input_norm_bias.raw_abi_view();
        raw.wq_b_weight = args.wq_b_weight.raw_handle();
        raw.wk_weight = args.wk_weight.raw_handle();
        raw.weights_proj_weight = args.weights_proj_weight.raw_handle();
        raw.k_norm_weight = args.k_norm_weight.raw_abi_view();
        raw.k_norm_bias = args.k_norm_bias.raw_abi_view();
        raw.k_cache = args.k_cache.raw_abi_view();
        raw.positions = args.positions.raw_abi_view();
        raw.seq_slots = args.seq_slots.raw_abi_view();
        raw.query_lens = args.query_lens.raw_abi_view();
        raw.selected_out = args.selected_out.raw_abi_view();
        raw.norm_eps = args.norm_eps;
        raw.q_amax_floor = args.q_amax_floor;
        raw.k_amax_floor = args.k_amax_floor;
        raw.num_heads = args.num_heads;
        raw.index_head_dim = args.index_head_dim;
        raw.topk = args.topk;
        raw.flags = if args.fp8_indexer {
            KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER
        } else {
            0
        };
        let call = require_fn(self.table.dsa_indexer, "dsa_indexer")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("dsa_indexer", status)
    }

    pub fn dsa_attention(
        &self,
        context: &Context,
        stream: &Stream,
        args: &DsaAttentionArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.q,
                &args.k,
                &args.v,
                &args.k_cache,
                &args.v_cache,
                &args.positions,
                &args.seq_slots,
                &args.query_lens,
                &args.out,
            ],
        )?;
        if let Some(selected) = args.selected_indices.as_ref() {
            context.validate_view(selected)?;
        }
        let mut raw = KestrelMistral5DsaAttentionArgs::new();
        raw.q = args.q.raw_abi_view();
        raw.k = args.k.raw_abi_view();
        raw.v = args.v.raw_abi_view();
        raw.k_cache = args.k_cache.raw_abi_view();
        raw.v_cache = args.v_cache.raw_abi_view();
        raw.positions = args.positions.raw_abi_view();
        raw.seq_slots = args.seq_slots.raw_abi_view();
        raw.query_lens = args.query_lens.raw_abi_view();
        raw.selected_indices = raw_optional_view(args.selected_indices.as_ref());
        raw.out = args.out.raw_abi_view();
        raw.softmax_scale = args.softmax_scale;
        raw.kv_cache_scale_floor = args.kv_cache_scale_floor;
        raw.num_q_heads = args.num_q_heads;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        raw.flags = if args.fp8_kv_cache {
            KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE
        } else {
            0
        };
        let call = require_fn(self.table.dsa_attention, "dsa_attention")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("dsa_attention", status)
    }

    pub fn latent_moe(
        &self,
        context: &Context,
        stream: &Stream,
        args: &LatentMoeArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.ffn_input,
                &args.shortcut,
                &args.routed_norm_weight,
                &args.out,
            ],
        )?;
        if let Some(bias) = args.router_bias.as_ref() {
            context.validate_view(bias)?;
        }
        context.validate_prepared_weight(args.gate_weight)?;
        context.validate_prepared_weight(args.routed_down_weight)?;
        context.validate_prepared_weight(args.routed_up_weight)?;
        context.validate_prepared_weight(args.shared_w1)?;
        context.validate_prepared_weight(args.shared_w2)?;
        if args.expert_w1.len() != args.expert_w2.len() {
            return Err(BackendError::invalid_argument(
                "latent_moe expert_w1 and expert_w2 must have the same length",
            ));
        }
        let mut expert_w1_ptrs = Vec::with_capacity(args.expert_w1.len());
        let mut expert_w2_ptrs = Vec::with_capacity(args.expert_w2.len());
        for weight in args.expert_w1 {
            context.validate_prepared_weight(weight)?;
            expert_w1_ptrs.push(weight.raw_handle());
        }
        for weight in args.expert_w2 {
            context.validate_prepared_weight(weight)?;
            expert_w2_ptrs.push(weight.raw_handle());
        }
        let mut raw = KestrelMistral5LatentMoeArgs::new();
        raw.ffn_input = args.ffn_input.raw_abi_view();
        raw.shortcut = args.shortcut.raw_abi_view();
        raw.gate_weight = args.gate_weight.raw_handle();
        raw.router_bias = raw_optional_view(args.router_bias.as_ref());
        raw.routed_down_weight = args.routed_down_weight.raw_handle();
        raw.routed_norm_weight = args.routed_norm_weight.raw_abi_view();
        raw.routed_up_weight = args.routed_up_weight.raw_handle();
        raw.expert_w1 = expert_w1_ptrs.as_ptr();
        raw.expert_w2 = expert_w2_ptrs.as_ptr();
        raw.shared_w1 = args.shared_w1.raw_handle();
        raw.shared_w2 = args.shared_w2.raw_handle();
        raw.out = args.out.raw_abi_view();
        raw.routed_scale = args.routed_scale;
        raw.clamp_scale = args.clamp_scale;
        raw.eps = args.eps;
        raw.num_experts = args.num_experts;
        raw.top_k = args.top_k;
        raw.hidden_size = args.hidden_size;
        raw.latent_size = args.latent_size;
        raw.expert_hidden_size = args.expert_hidden_size;
        raw.shared_hidden_size = args.shared_hidden_size;
        raw.flags = if args.bias_on_logits {
            KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS
        } else {
            0
        };
        let call = require_fn(self.table.latent_moe, "latent_moe")?;
        // SAFETY: same live context and all prepared weights belong to it; expert
        // pointer arrays remain alive on the stack for the duration of this call.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("latent_moe", status)
    }

    pub fn latent_moe_route(
        &self,
        context: &Context,
        stream: &Stream,
        args: &LatentMoeRouteArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[&args.shortcut, &args.selected_idx, &args.selected_weight],
        )?;
        if let Some(bias) = args.router_bias.as_ref() {
            context.validate_view(bias)?;
        }
        context.validate_prepared_weight(args.gate_weight)?;
        let mut raw = KestrelMistral5LatentMoeRouteArgs::new();
        raw.shortcut = args.shortcut.raw_abi_view();
        raw.gate_weight = args.gate_weight.raw_handle();
        raw.router_bias = raw_optional_view(args.router_bias.as_ref());
        raw.selected_idx = args.selected_idx.raw_abi_view();
        raw.selected_weight = args.selected_weight.raw_abi_view();
        raw.routed_scale = args.routed_scale;
        raw.num_experts = args.num_experts;
        raw.top_k = args.top_k;
        raw.hidden_size = args.hidden_size;
        raw.flags = if args.bias_on_logits {
            KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS
        } else {
            0
        };
        let call = require_fn(self.table.latent_moe_route, "latent_moe_route")?;
        // SAFETY: same live context and prepared weight belongs to it; raw is
        // initialized on the stack for the duration of this call.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("latent_moe_route", status)
    }

    pub fn latent_moe_cached(
        &self,
        context: &Context,
        stream: &Stream,
        args: &LatentMoeCachedArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[
                &args.ffn_input,
                &args.shortcut,
                &args.routed_norm_weight,
                &args.expert_slots,
                &args.selected_idx,
                &args.selected_weight,
                &args.out,
            ],
        )?;
        context.validate_prepared_weight(args.routed_down_weight)?;
        context.validate_prepared_weight(args.routed_up_weight)?;
        context.validate_prepared_weight(args.shared_w1)?;
        context.validate_prepared_weight(args.shared_w2)?;
        if args.pool.context().raw_handle() != context.raw_handle() {
            return Err(BackendError::invalid_argument(
                "latent_moe_cached expert pool belongs to a different backend context",
            ));
        }
        let layout = args.pool.layout();
        let expected_gate_up_rows = args.expert_hidden_size.checked_mul(2);
        if expected_gate_up_rows != Some(layout.gate_up_rows)
            || layout.gate_up_cols != args.latent_size
            || layout.down_rows != args.latent_size
            || layout.down_cols != args.expert_hidden_size
        {
            return Err(BackendError::invalid_argument(format!(
                "latent_moe_cached expert pool layout {:?} does not match gate_up [{}, {}], down [{}, {}]",
                layout,
                2u32.checked_mul(args.expert_hidden_size).unwrap_or(0),
                args.latent_size,
                args.latent_size,
                args.expert_hidden_size,
            )));
        }
        let mut raw = KestrelMistral5LatentMoeCachedArgs::new();
        raw.ffn_input = args.ffn_input.raw_abi_view();
        raw.shortcut = args.shortcut.raw_abi_view();
        raw.routed_down_weight = args.routed_down_weight.raw_handle();
        raw.routed_norm_weight = args.routed_norm_weight.raw_abi_view();
        raw.routed_up_weight = args.routed_up_weight.raw_handle();
        raw.shared_w1 = args.shared_w1.raw_handle();
        raw.shared_w2 = args.shared_w2.raw_handle();
        raw.expert_pool = args.pool.raw_handle();
        raw.expert_slots = args.expert_slots.raw_abi_view();
        raw.selected_idx = args.selected_idx.raw_abi_view();
        raw.selected_weight = args.selected_weight.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.clamp_scale = args.clamp_scale;
        raw.eps = args.eps;
        raw.num_experts = args.num_experts;
        raw.top_k = args.top_k;
        raw.hidden_size = args.hidden_size;
        raw.latent_size = args.latent_size;
        raw.expert_hidden_size = args.expert_hidden_size;
        raw.shared_hidden_size = args.shared_hidden_size;
        let call = require_fn(self.table.latent_moe_cached, "latent_moe_cached")?;
        // SAFETY: same live context; pool, prepared weights and all tensor views
        // belong to it and remain alive for this call; raw is initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("latent_moe_cached", status)
    }
}

#[allow(
    clippy::expect_used,
    reason = "The ABI extension name is a static ASCII C string"
)]
fn extension_name() -> &'static str {
    KESTREL_MISTRAL5_EXT_NAME
        .to_str()
        .expect("mistral5.ops extension name is valid UTF-8")
}

fn validate_views(context: &Context, views: &[&TensorView<'_>]) -> Result<(), BackendError> {
    for &view in views {
        context.validate_view(view)?;
    }
    Ok(())
}

fn raw_optional_view(view: Option<&TensorView<'_>>) -> KestrelTensorView {
    match view {
        Some(view) => view.raw_abi_view(),
        None => empty_tensor_view(),
    }
}

fn require_fn<T: Copy>(function: Option<T>, field: &'static str) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "mistral5.ops extension is missing function pointer `{field}`"
        ))
    })
}

pub(super) fn validate_and_copy_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelMistral5ExtensionV1, BackendError> {
    if version != KESTREL_MISTRAL5_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "mistral5.ops extension version {version} does not match expected {KESTREL_MISTRAL5_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_MISTRAL5_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "mistral5.ops extension vtable_size {vtable_size} is smaller than {KESTREL_MISTRAL5_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "mistral5.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_size >= KESTREL_MISTRAL5_EXT_V1_SIZE (80) guarantees the first
    // struct_size field is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_MISTRAL5_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "mistral5.ops extension table struct_size {header_size} is smaller than {KESTREL_MISTRAL5_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_MISTRAL5_EXT_V1_SIZE bytes as validated
    // above; read_unaligned reads a fully initialized v1 table.
    let copied = unsafe {
        vtable_ptr
            .cast::<KestrelMistral5ExtensionV1>()
            .read_unaligned()
    };
    if copied.version != KESTREL_MISTRAL5_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "mistral5.ops extension table version {} does not match expected {KESTREL_MISTRAL5_EXT_VERSION}",
            copied.version
        )));
    }
    for (present, field) in [
        (copied.wide_read.is_some(), "wide_read"),
        (copied.wide_write.is_some(), "wide_write"),
        (copied.clamped_relu2.is_some(), "clamped_relu2"),
        (copied.gdp.is_some(), "gdp"),
        (copied.dsa_indexer.is_some(), "dsa_indexer"),
        (copied.dsa_attention.is_some(), "dsa_attention"),
        (copied.latent_moe.is_some(), "latent_moe"),
        (copied.latent_moe_route.is_some(), "latent_moe_route"),
        (copied.latent_moe_cached.is_some(), "latent_moe_cached"),
    ] {
        if !present {
            return Err(BackendError::abi(format!(
                "mistral5.ops extension table is missing function pointer `{field}`"
            )));
        }
    }
    Ok(copied)
}
