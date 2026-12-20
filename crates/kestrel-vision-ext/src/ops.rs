// SPDX-License-Identifier: Apache-2.0

use core::ffi::c_void;

use kestrel_backend::{
    BackendError, Context, ExtensionTable, Plugin, Stream, TensorView, check_backend_status,
};
use kestrel_backend_abi::{KestrelTensorView, empty_tensor_view};

use crate::{
    KESTREL_VISION_EXT_ABI_MAJOR, KESTREL_VISION_EXT_ABI_MINOR, KESTREL_VISION_EXT_NAME,
    KESTREL_VISION_EXT_V1_SIZE, KESTREL_VISION_EXT_VERSION, KestrelVisionApi,
    KestrelVisionGeluArgs, KestrelVisionLayernormArgs, KestrelVisionNormalizePatchifyArgs,
    KestrelVisionRope2dArgs, KestrelVisionRowGatherArgs, KestrelVisionScatterEmbedArgs,
    KestrelVisionSpatialMergeArgs, KestrelVisionVarlenSdpaArgs,
};

/// Safe mirror of `KestrelVisionNormalizePatchifyArgs`.
#[derive(Debug)]
pub struct NormalizePatchifyArgs<'a> {
    pub src: TensorView<'a>,
    pub dst: TensorView<'a>,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub num_patches: u32,
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub patch_dim: u32,
    pub flags: u32,
}

/// Safe mirror of `KestrelVisionLayernormArgs`.
#[derive(Debug)]
pub struct LayernormArgs<'a> {
    pub input: TensorView<'a>,
    pub weight: TensorView<'a>,
    pub bias: Option<TensorView<'a>>,
    pub out: TensorView<'a>,
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
}

/// Safe mirror of `KestrelVisionGeluArgs`.
#[derive(Debug)]
pub struct GeluArgs<'a> {
    pub input: TensorView<'a>,
    pub out: TensorView<'a>,
    pub count: u32,
    pub flags: u32,
}

/// Safe mirror of `KestrelVisionRope2dArgs`.
#[derive(Debug)]
pub struct Rope2dArgs<'a> {
    pub q: TensorView<'a>,
    pub k: TensorView<'a>,
    pub cos: TensorView<'a>,
    pub sin: TensorView<'a>,
    pub tokens: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub flags: u32,
}

/// Safe mirror of `KestrelVisionVarlenSdpaArgs`.
#[derive(Debug)]
pub struct VarlenSdpaArgs<'a> {
    pub q: TensorView<'a>,
    pub k: TensorView<'a>,
    pub v: TensorView<'a>,
    pub out: TensorView<'a>,
    pub cu_seqlens: TensorView<'a>,
    pub softmax_scale: f32,
    pub num_seqs: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub flags: u32,
}

/// Safe mirror of `KestrelVisionSpatialMergeArgs`.
#[derive(Debug)]
pub struct SpatialMergeArgs<'a> {
    pub input: TensorView<'a>,
    pub output: TensorView<'a>,
    pub grid_hw: TensorView<'a>,
    pub cu_seqlens: TensorView<'a>,
    pub num_images: u32,
    pub num_patches: u32,
    pub hidden_size: u32,
    pub merge_size: u32,
    pub flags: u32,
}

/// Safe mirror of `KestrelVisionRowGatherArgs`.
#[derive(Debug)]
pub struct RowGatherArgs<'a> {
    pub src: TensorView<'a>,
    pub indices: TensorView<'a>,
    pub dst: TensorView<'a>,
    pub flags: u32,
}

/// Safe mirror of `KestrelVisionScatterEmbedArgs`.
#[derive(Debug)]
pub struct ScatterEmbedArgs<'a> {
    pub src: TensorView<'a>,
    pub positions: TensorView<'a>,
    pub dst: TensorView<'a>,
    pub count: u32,
    pub tokens: u32,
    pub hidden_size: u32,
    pub flags: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct VisionOps {
    table: KestrelVisionApi,
}

impl VisionOps {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_VISION_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table = context.query_extension(extension_name(), KESTREL_VISION_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied = validate_and_copy_vision_table(
            table.version(),
            table.raw_vtable_ptr(),
            table.vtable_size(),
        )?;
        Ok(Self { table: copied })
    }

    pub fn normalize_patchify(
        &self,
        context: &Context,
        stream: &Stream,
        args: &NormalizePatchifyArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.src, &args.dst])?;
        let mut raw = KestrelVisionNormalizePatchifyArgs::new();
        raw.flags = args.flags;
        raw.src = args.src.raw_abi_view();
        raw.dst = args.dst.raw_abi_view();
        raw.mean = args.mean;
        raw.std = args.std;
        raw.num_patches = args.num_patches;
        raw.patch_size = args.patch_size;
        raw.temporal_patch_size = args.temporal_patch_size;
        raw.patch_dim = args.patch_dim;
        let call = require_vision_fn(self.table.normalize_patchify, "normalize_patchify")?;
        // SAFETY: context/stream and all tensor handles belong to the same live
        // context and remain alive for this call; raw is initialized on the stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("normalize_patchify", status)
    }

    pub fn layernorm(
        &self,
        context: &Context,
        stream: &Stream,
        args: &LayernormArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.input, &args.weight, &args.out])?;
        if let Some(bias) = args.bias.as_ref() {
            context.validate_view(bias)?;
        }
        let mut raw = KestrelVisionLayernormArgs::new();
        raw.input = args.input.raw_abi_view();
        raw.weight = args.weight.raw_abi_view();
        raw.bias = raw_optional_view(args.bias.as_ref());
        raw.out = args.out.raw_abi_view();
        raw.rows = args.rows;
        raw.cols = args.cols;
        raw.eps = args.eps;
        let call = require_vision_fn(self.table.layernorm, "layernorm")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("layernorm", status)
    }

    pub fn gelu(
        &self,
        context: &Context,
        stream: &Stream,
        args: &GeluArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.input, &args.out])?;
        let mut raw = KestrelVisionGeluArgs::new();
        raw.flags = args.flags;
        raw.input = args.input.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.count = args.count;
        let call = require_vision_fn(self.table.gelu, "gelu")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("gelu", status)
    }

    pub fn rope_2d(
        &self,
        context: &Context,
        stream: &Stream,
        args: &Rope2dArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.q, &args.k, &args.cos, &args.sin])?;
        let mut raw = KestrelVisionRope2dArgs::new();
        raw.flags = args.flags;
        raw.q = args.q.raw_abi_view();
        raw.k = args.k.raw_abi_view();
        raw.cos = args.cos.raw_abi_view();
        raw.sin = args.sin.raw_abi_view();
        raw.tokens = args.tokens;
        raw.num_q_heads = args.num_q_heads;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        let call = require_vision_fn(self.table.rope_2d, "rope_2d")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("rope_2d", status)
    }

    pub fn varlen_sdpa(
        &self,
        context: &Context,
        stream: &Stream,
        args: &VarlenSdpaArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[&args.q, &args.k, &args.v, &args.out, &args.cu_seqlens],
        )?;
        let mut raw = KestrelVisionVarlenSdpaArgs::new();
        raw.flags = args.flags;
        raw.q = args.q.raw_abi_view();
        raw.k = args.k.raw_abi_view();
        raw.v = args.v.raw_abi_view();
        raw.out = args.out.raw_abi_view();
        raw.cu_seqlens = args.cu_seqlens.raw_abi_view();
        raw.softmax_scale = args.softmax_scale;
        raw.num_seqs = args.num_seqs;
        raw.num_q_heads = args.num_q_heads;
        raw.num_kv_heads = args.num_kv_heads;
        raw.head_dim = args.head_dim;
        let call = require_vision_fn(self.table.varlen_sdpa, "varlen_sdpa")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("varlen_sdpa", status)
    }

    pub fn spatial_merge(
        &self,
        context: &Context,
        stream: &Stream,
        args: &SpatialMergeArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(
            context,
            &[&args.input, &args.output, &args.grid_hw, &args.cu_seqlens],
        )?;
        let mut raw = KestrelVisionSpatialMergeArgs::new();
        raw.flags = args.flags;
        raw.input = args.input.raw_abi_view();
        raw.output = args.output.raw_abi_view();
        raw.grid_hw = args.grid_hw.raw_abi_view();
        raw.cu_seqlens = args.cu_seqlens.raw_abi_view();
        raw.num_images = args.num_images;
        raw.num_patches = args.num_patches;
        raw.hidden_size = args.hidden_size;
        raw.merge_size = args.merge_size;
        let call = require_vision_fn(self.table.spatial_merge, "spatial_merge")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("spatial_merge", status)
    }

    pub fn row_gather(
        &self,
        context: &Context,
        stream: &Stream,
        args: &RowGatherArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.src, &args.indices, &args.dst])?;
        let mut raw = KestrelVisionRowGatherArgs::new();
        raw.flags = args.flags;
        raw.src = args.src.raw_abi_view();
        raw.indices = args.indices.raw_abi_view();
        raw.dst = args.dst.raw_abi_view();
        let call = require_vision_fn(self.table.row_gather, "row_gather")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("row_gather", status)
    }

    pub fn scatter_embed(
        &self,
        context: &Context,
        stream: &Stream,
        args: &ScatterEmbedArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        validate_views(context, &[&args.src, &args.positions, &args.dst])?;
        let mut raw = KestrelVisionScatterEmbedArgs::new();
        raw.flags = args.flags;
        raw.src = args.src.raw_abi_view();
        raw.positions = args.positions.raw_abi_view();
        raw.dst = args.dst.raw_abi_view();
        raw.count = args.count;
        raw.tokens = args.tokens;
        raw.hidden_size = args.hidden_size;
        let call = require_vision_fn(self.table.scatter_embed, "scatter_embed")?;
        // SAFETY: same live context; raw initialized on stack.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("scatter_embed", status)
    }
}

#[allow(
    clippy::expect_used,
    reason = "The ABI extension name is a static ASCII C string"
)]
fn extension_name() -> &'static str {
    KESTREL_VISION_EXT_NAME
        .to_str()
        .expect("kestrel.vision.ops extension name is valid UTF-8")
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

fn require_vision_fn<T: Copy>(function: Option<T>, field: &'static str) -> Result<T, BackendError> {
    function.ok_or_else(|| {
        BackendError::abi(format!(
            "kestrel.vision.ops extension is missing function pointer `{field}`"
        ))
    })
}

fn validate_and_copy_vision_table(
    version: u32,
    vtable_ptr: *const c_void,
    vtable_size: u32,
) -> Result<KestrelVisionApi, BackendError> {
    if version != KESTREL_VISION_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "kestrel.vision.ops extension version {version} does not match expected {KESTREL_VISION_EXT_VERSION}"
        )));
    }
    if vtable_size < KESTREL_VISION_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "kestrel.vision.ops extension vtable_size {vtable_size} is smaller than {KESTREL_VISION_EXT_V1_SIZE}"
        )));
    }
    if vtable_ptr.is_null() {
        return Err(BackendError::abi(
            "kestrel.vision.ops extension returned a null vtable pointer",
        ));
    }
    // SAFETY: vtable_size >= KESTREL_VISION_EXT_V1_SIZE (80) guarantees the
    // header is readable; read_unaligned tolerates unaligned tables.
    let header_size = unsafe { vtable_ptr.cast::<u32>().read_unaligned() };
    if header_size < KESTREL_VISION_EXT_V1_SIZE {
        return Err(BackendError::abi(format!(
            "kestrel.vision.ops extension table struct_size {header_size} is smaller than {KESTREL_VISION_EXT_V1_SIZE}"
        )));
    }
    // SAFETY: the table is at least KESTREL_VISION_EXT_V1_SIZE bytes as
    // validated above; read_unaligned reads a fully initialized v1 table.
    let copied = unsafe { vtable_ptr.cast::<KestrelVisionApi>().read_unaligned() };
    if copied.version != KESTREL_VISION_EXT_VERSION {
        return Err(BackendError::abi(format!(
            "kestrel.vision.ops extension table version {} does not match expected {KESTREL_VISION_EXT_VERSION}",
            copied.version
        )));
    }
    if copied.abi_major != KESTREL_VISION_EXT_ABI_MAJOR
        || copied.abi_minor != KESTREL_VISION_EXT_ABI_MINOR
    {
        return Err(BackendError::abi(format!(
            "kestrel.vision.ops extension table ABI {}.{} does not match expected {KESTREL_VISION_EXT_ABI_MAJOR}.{KESTREL_VISION_EXT_ABI_MINOR}",
            copied.abi_major, copied.abi_minor
        )));
    }
    for (present, field) in [
        (copied.normalize_patchify.is_some(), "normalize_patchify"),
        (copied.layernorm.is_some(), "layernorm"),
        (copied.gelu.is_some(), "gelu"),
        (copied.rope_2d.is_some(), "rope_2d"),
        (copied.varlen_sdpa.is_some(), "varlen_sdpa"),
        (copied.spatial_merge.is_some(), "spatial_merge"),
        (copied.row_gather.is_some(), "row_gather"),
        (copied.scatter_embed.is_some(), "scatter_embed"),
    ] {
        if !present {
            return Err(BackendError::abi(format!(
                "kestrel.vision.ops extension table is missing function pointer `{field}`"
            )));
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_backend_abi::{KESTREL_OK, KestrelContext, KestrelStatus, KestrelStream};

    macro_rules! stub_fn {
        ($name:ident, $args:ty) => {
            unsafe extern "C" fn $name(
                _context: *mut KestrelContext,
                _stream: *mut KestrelStream,
                _args: *const $args,
            ) -> KestrelStatus {
                KESTREL_OK
            }
        };
    }

    stub_fn!(stub_normalize_patchify, KestrelVisionNormalizePatchifyArgs);
    stub_fn!(stub_layernorm, KestrelVisionLayernormArgs);
    stub_fn!(stub_gelu, KestrelVisionGeluArgs);
    stub_fn!(stub_rope_2d, KestrelVisionRope2dArgs);
    stub_fn!(stub_varlen_sdpa, KestrelVisionVarlenSdpaArgs);
    stub_fn!(stub_spatial_merge, KestrelVisionSpatialMergeArgs);
    stub_fn!(stub_row_gather, KestrelVisionRowGatherArgs);
    stub_fn!(stub_scatter_embed, KestrelVisionScatterEmbedArgs);

    fn full_table() -> KestrelVisionApi {
        let mut table = crate::empty_vision_api();
        table.normalize_patchify = Some(stub_normalize_patchify);
        table.layernorm = Some(stub_layernorm);
        table.gelu = Some(stub_gelu);
        table.rope_2d = Some(stub_rope_2d);
        table.varlen_sdpa = Some(stub_varlen_sdpa);
        table.spatial_merge = Some(stub_spatial_merge);
        table.row_gather = Some(stub_row_gather);
        table.scatter_embed = Some(stub_scatter_embed);
        table
    }

    #[allow(
        clippy::type_complexity,
        reason = "Preserve the typed tensor tuple at this boundary"
    )]
    #[test]
    fn vision_table_copy_validates_header_version_abi_size_and_entries() {
        let table = full_table();
        let pointer = (&table as *const KestrelVisionApi).cast::<c_void>();
        let copied = validate_and_copy_vision_table(
            KESTREL_VISION_EXT_VERSION,
            pointer,
            KESTREL_VISION_EXT_V1_SIZE,
        )
        .expect("valid table");
        assert_eq!(copied.struct_size, KESTREL_VISION_EXT_V1_SIZE);
        assert_eq!(copied.version, KESTREL_VISION_EXT_VERSION);
        assert_eq!(copied.abi_major, KESTREL_VISION_EXT_ABI_MAJOR);
        assert_eq!(copied.abi_minor, KESTREL_VISION_EXT_ABI_MINOR);
        assert!(copied.normalize_patchify.is_some());
        assert!(copied.layernorm.is_some());
        assert!(copied.gelu.is_some());
        assert!(copied.rope_2d.is_some());
        assert!(copied.varlen_sdpa.is_some());
        assert!(copied.spatial_merge.is_some());
        assert!(copied.row_gather.is_some());
        assert!(copied.scatter_embed.is_some());

        assert!(matches!(
            validate_and_copy_vision_table(0, pointer, KESTREL_VISION_EXT_V1_SIZE),
            Err(BackendError::Abi { .. })
        ));
        assert!(matches!(
            validate_and_copy_vision_table(
                KESTREL_VISION_EXT_VERSION,
                pointer,
                KESTREL_VISION_EXT_V1_SIZE - 1
            ),
            Err(BackendError::Abi { .. })
        ));
        assert!(matches!(
            validate_and_copy_vision_table(
                KESTREL_VISION_EXT_VERSION,
                std::ptr::null(),
                KESTREL_VISION_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut short_header = full_table();
        short_header.struct_size = KESTREL_VISION_EXT_V1_SIZE - 1;
        let short_pointer = (&short_header as *const KestrelVisionApi).cast::<c_void>();
        assert!(matches!(
            validate_and_copy_vision_table(
                KESTREL_VISION_EXT_VERSION,
                short_pointer,
                KESTREL_VISION_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mut wrong_table_version = full_table();
        wrong_table_version.version = KESTREL_VISION_EXT_VERSION + 1;
        let wrong_pointer = (&wrong_table_version as *const KestrelVisionApi).cast::<c_void>();
        assert!(matches!(
            validate_and_copy_vision_table(
                KESTREL_VISION_EXT_VERSION,
                wrong_pointer,
                KESTREL_VISION_EXT_V1_SIZE
            ),
            Err(BackendError::Abi { .. })
        ));

        let mutations: [(fn(&mut KestrelVisionApi), &str); 10] = [
            (|t: &mut KestrelVisionApi| t.abi_major = 2, "ABI"),
            (|t: &mut KestrelVisionApi| t.abi_minor = 2, "ABI"),
            (
                |t: &mut KestrelVisionApi| t.normalize_patchify = None,
                "normalize_patchify",
            ),
            (|t: &mut KestrelVisionApi| t.layernorm = None, "layernorm"),
            (|t: &mut KestrelVisionApi| t.gelu = None, "gelu"),
            (|t: &mut KestrelVisionApi| t.rope_2d = None, "rope_2d"),
            (
                |t: &mut KestrelVisionApi| t.varlen_sdpa = None,
                "varlen_sdpa",
            ),
            (
                |t: &mut KestrelVisionApi| t.spatial_merge = None,
                "spatial_merge",
            ),
            (|t: &mut KestrelVisionApi| t.row_gather = None, "row_gather"),
            (
                |t: &mut KestrelVisionApi| t.scatter_embed = None,
                "scatter_embed",
            ),
        ];
        for (mutated, field) in mutations {
            let mut table = full_table();
            mutated(&mut table);
            let pointer = (&table as *const KestrelVisionApi).cast::<c_void>();
            let error = validate_and_copy_vision_table(
                KESTREL_VISION_EXT_VERSION,
                pointer,
                KESTREL_VISION_EXT_V1_SIZE,
            )
            .expect_err("invalid table");
            assert!(matches!(error, BackendError::Abi { .. }));
            assert!(
                error.to_string().contains(field),
                "expected `{field}` in error, got {error}"
            );
        }
    }
}
