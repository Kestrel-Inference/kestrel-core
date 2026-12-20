// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::BackendError;
use kestrel_backend_abi::*;
use kestrel_model_mistral5_ext::*;

use super::{F32, open_target, upload_f32, view};

fn raw_table(plugin: &kestrel_backend::Plugin) -> KestrelMistral5ExtensionV1 {
    let table = plugin
        .query_extension("mistral5.ops", KESTREL_MISTRAL5_EXT_VERSION)
        .expect("query mistral5.ops");
    assert_eq!(table.version(), KESTREL_MISTRAL5_EXT_VERSION);
    assert_eq!(table.vtable_size(), KESTREL_MISTRAL5_EXT_V1_SIZE);
    // SAFETY: version/vtable_size validated; table is plugin-owned for plugin lifetime.
    let raw = unsafe {
        table
            .raw_vtable_ptr()
            .cast::<KestrelMistral5ExtensionV1>()
            .read_unaligned()
    };
    assert_eq!(raw.struct_size, 80);
    assert_eq!(raw.version, KESTREL_MISTRAL5_EXT_VERSION);
    assert!(raw.wide_read.is_some() && raw.wide_write.is_some() && raw.clamped_relu2.is_some());
    assert!(raw.gdp.is_some() && raw.dsa_indexer.is_some() && raw.dsa_attention.is_some());
    assert!(raw.latent_moe.is_some());
    assert!(raw.latent_moe_route.is_some() && raw.latent_moe_cached.is_some());
    raw
}

#[test]
#[ignore = "requires built plugin cdylib; run conformance with the NVIDIA plugin"]
fn mistral5_extension_raw_validation_paths() {
    let Some(backend) = open_target() else {
        eprintln!("skipping mistral5_extension_raw_validation_paths: plugin not built");
        return;
    };
    let wrong = backend
        .plugin
        .query_extension("mistral5.ops", KESTREL_MISTRAL5_EXT_VERSION + 1);
    let unsupported =
        matches!(wrong, Err(BackendError::Status { code, .. }) if code == KESTREL_ERR_UNSUPPORTED);
    assert!(unsupported);
    let raw = raw_table(&backend.plugin);
    let (ctx, stream) = (backend.ctx.raw_handle(), backend.stream.raw_handle());
    let inv = KESTREL_ERR_INVALID_ARG;
    macro_rules! call {
        ($f:expr, $args:expr) => {
            unsafe { $f.unwrap()(ctx, stream, $args) }
        };
    }
    macro_rules! empty_flags {
        ($fn:ident, $ty:ident, $flags:expr) => {{
            assert_eq!(call!(raw.$fn, &$ty::new()), inv);
            let mut a = $ty::new();
            a.flags = $flags;
            assert_eq!(call!(raw.$fn, &a), inv);
        }};
    }
    empty_flags!(wide_read, KestrelMistral5WideReadArgs, 1);
    empty_flags!(wide_write, KestrelMistral5WideWriteArgs, 1);
    empty_flags!(clamped_relu2, KestrelMistral5ClampedRelu2Args, 1);
    empty_flags!(gdp, KestrelMistral5GdpArgs, 2);
    empty_flags!(dsa_indexer, KestrelMistral5DsaIndexerArgs, 2);
    empty_flags!(dsa_attention, KestrelMistral5DsaAttentionArgs, 2);
    empty_flags!(latent_moe, KestrelMistral5LatentMoeArgs, 2);
    empty_flags!(latent_moe_route, KestrelMistral5LatentMoeRouteArgs, 2);
    empty_flags!(latent_moe_cached, KestrelMistral5LatentMoeCachedArgs, 1);
    assert_eq!(call!(raw.wide_read, core::ptr::null()), inv);
    assert_eq!(call!(raw.latent_moe_route, core::ptr::null()), inv);
    assert_eq!(call!(raw.latent_moe_cached, core::ptr::null()), inv);
    let mut short = KestrelMistral5WideReadArgs::new();
    short.struct_size -= 1;
    assert_eq!(call!(raw.wide_read, &short), inv);
    let (c, s) = (&backend.ctx, &backend.stream);
    let input = upload_f32(c, s, &[1.0f32, -1.0, 2.0, -2.0], F32);
    let out = c.alloc_buffer(16).unwrap();
    let mut cr = KestrelMistral5ClampedRelu2Args::new();
    cr.input = view(&input, F32, &[2, 2]).raw_abi_view();
    cr.out = view(&out, F32, &[2, 2]).raw_abi_view();
    cr.clamp_scale = 16.0;
    assert_eq!(call!(raw.clamped_relu2, &cr), KESTREL_OK);
    let mut bad = cr;
    bad.clamp_scale = 0.0;
    assert_eq!(call!(raw.clamped_relu2, &bad), inv);
    bad.clamp_scale = 16.0;
    let mut alias = cr;
    alias.out = view(&input, F32, &[2, 2]).raw_abi_view();
    alias.input = alias.out;
    assert_eq!(call!(raw.clamped_relu2, &alias), inv);
    let int_buf = c.alloc_buffer(16).unwrap();
    bad.input = view(&int_buf, KESTREL_DTYPE_INT32, &[2, 2]).raw_abi_view();
    assert_eq!(call!(raw.clamped_relu2, &bad), KESTREL_ERR_UNSUPPORTED);
    let ffn = upload_f32(c, s, &[0.0f32; 4], F32);
    let norm = upload_f32(c, s, &[1.0f32, 1.0, 1.0], F32);
    let moe_out = c.alloc_buffer(16).unwrap();
    let mut moe = KestrelMistral5LatentMoeArgs::new();
    moe.ffn_input = view(&ffn, F32, &[1, 4]).raw_abi_view();
    moe.shortcut = moe.ffn_input;
    moe.routed_norm_weight = view(&norm, F32, &[3]).raw_abi_view();
    moe.out = view(&moe_out, F32, &[1, 4]).raw_abi_view();
    moe.routed_scale = 1.0;
    moe.clamp_scale = 16.0;
    moe.eps = 1e-5;
    moe.num_experts = 2;
    moe.top_k = 3;
    moe.hidden_size = 4;
    moe.latent_size = 3;
    moe.expert_hidden_size = 4;
    moe.shared_hidden_size = 3;
    assert_eq!(call!(raw.latent_moe, &moe), inv);
    moe.top_k = 1;
    let fake = 0u64;
    moe.gate_weight =
        &fake as *const u64 as *const kestrel_backend_abi::KestrelPreparedWeight as *mut _;
    assert_eq!(call!(raw.latent_moe, &moe), inv);

    // Route/cached raw validation: valid shapes with a null pool and bad flags.
    let idx = c.alloc_buffer(16).unwrap();
    let weight = c.alloc_buffer(16).unwrap();
    let mut route = KestrelMistral5LatentMoeRouteArgs::new();
    route.shortcut = view(&ffn, F32, &[1, 4]).raw_abi_view();
    route.gate_weight = fake as *const kestrel_backend_abi::KestrelPreparedWeight as *mut _;
    route.selected_idx = view(&idx, KESTREL_DTYPE_UINT32, &[1, 2]).raw_abi_view();
    route.selected_weight = view(&weight, F32, &[1, 2]).raw_abi_view();
    route.routed_scale = 1.0;
    route.num_experts = 2;
    route.top_k = 2;
    route.hidden_size = 4;
    assert_eq!(call!(raw.latent_moe_route, &route), inv);
    let mut cached = KestrelMistral5LatentMoeCachedArgs::new();
    cached.ffn_input = view(&ffn, F32, &[1, 4]).raw_abi_view();
    cached.shortcut = cached.ffn_input;
    cached.routed_norm_weight = view(&norm, F32, &[3]).raw_abi_view();
    cached.expert_pool = core::ptr::null_mut();
    cached.expert_slots = view(&idx, KESTREL_DTYPE_UINT32, &[2]).raw_abi_view();
    cached.selected_idx = view(&idx, KESTREL_DTYPE_UINT32, &[1, 2]).raw_abi_view();
    cached.selected_weight = view(&weight, F32, &[1, 2]).raw_abi_view();
    cached.out = view(&moe_out, F32, &[1, 4]).raw_abi_view();
    cached.clamp_scale = 16.0;
    cached.eps = 1e-5;
    cached.num_experts = 2;
    cached.top_k = 2;
    cached.hidden_size = 4;
    cached.latent_size = 3;
    cached.expert_hidden_size = 4;
    cached.shared_hidden_size = 3;
    assert_eq!(call!(raw.latent_moe_cached, &cached), inv);
}
