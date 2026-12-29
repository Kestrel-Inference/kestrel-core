// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    BackendError, Context, ExtensionTable, Plugin, Stream, TensorView, check_backend_status,
};

use core::ffi::CStr;

use kestrel_backend_abi::{
    KestrelContext, KestrelPreparedWeight, KestrelStatus, KestrelStream, KestrelTensorView,
};

/// Safe wrapper around the optional `qwen4.moe.ring` device routing ring
/// extension. Callers must query `ring_support` before using the ring and
/// fall back to the host-readback path when the mapped bit is clear or the
/// extension is absent.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeRingOps {
    table: KestrelQwen4MoeRingExtensionV1,
}

impl Qwen4MoeRingOps {
    pub fn query(plugin: &Plugin) -> Result<Self, BackendError> {
        let table = plugin.query_extension(extension_name(), KESTREL_QWEN4_MOE_RING_EXT_VERSION)?;
        Self::from_table(&table)
    }

    pub fn from_context(context: &Context) -> Result<Self, BackendError> {
        let table =
            context.query_extension(extension_name(), KESTREL_QWEN4_MOE_RING_EXT_VERSION)?;
        Self::from_table(&table)
    }

    fn from_table(table: &ExtensionTable) -> Result<Self, BackendError> {
        let copied = kestrel_backend::copy_extension_table::<KestrelQwen4MoeRingExtensionV1>(
            "qwen4.moe.ring",
            KESTREL_QWEN4_MOE_RING_EXT_VERSION,
            KESTREL_QWEN4_MOE_RING_EXT_V1_SIZE,
            table,
            validate_ring_table,
        )?;
        Ok(Self { table: copied })
    }

    /// Capability bits for this context's device (`KESTREL_QWEN4_RING_SUPPORT_MAPPED`).
    pub fn support(&self, context: &Context) -> Result<u32, BackendError> {
        let call = self.table.ring_support.ok_or_else(|| {
            BackendError::abi("qwen4.moe.ring extension is missing `ring_support`")
        })?;
        let mut flags = 0u32;
        // SAFETY: context is a live handle owned by the caller; flags is a valid out pointer.
        let status = unsafe { call(context.raw_handle(), &mut flags) };
        check_backend_status("ring_support", status)?;
        Ok(flags)
    }

    /// Router selection plus publish of the selected entries to mapped host
    /// memory behind a doorbell word.
    pub fn moe_route_publish(
        &self,
        context: &Context,
        stream: &Stream,
        args: &RingRoutePublishArgs<'_>,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        context.validate_view(&args.hidden)?;
        context.validate_view(&args.selected_idx)?;
        context.validate_view(&args.selected_prob)?;
        context.validate_prepared_weight(args.router_weight)?;
        let call = self.table.moe_route_publish.ok_or_else(|| {
            BackendError::abi("qwen4.moe.ring extension is missing `moe_route_publish`")
        })?;
        let raw = args.raw();
        // SAFETY: context/stream and every view/weight handle belong to the same live
        // context; raw is fully initialized on the stack and the mapped addresses stay
        // valid for the call.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("moe_route_publish", status)
    }

    /// Bounded device wait on one flight slot until it is answered.
    pub fn ring_wait(
        &self,
        context: &Context,
        stream: &Stream,
        args: &RingWaitArgs,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        let call = self
            .table
            .ring_wait
            .ok_or_else(|| BackendError::abi("qwen4.moe.ring extension is missing `ring_wait`"))?;
        let raw = args.raw();
        // SAFETY: context/stream are live handles; raw is fully initialized and the
        // mapped words stay valid for the call.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("ring_wait", status)
    }

    /// Enters the driver once on `stream` so device writes into mapped host
    /// memory become host-visible to a polling host; never synchronizes.
    pub fn ring_poke(&self, context: &Context, stream: &Stream) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        let call = self
            .table
            .ring_poke
            .ok_or_else(|| BackendError::abi("qwen4.moe.ring extension is missing `ring_poke`"))?;
        // SAFETY: context/stream are live handles of the same context.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle()) };
        check_backend_status("ring_poke", status)
    }

    /// Device-side answer after asynchronously uploaded slot tables: releases
    /// `step` (or `step | ANSWER_FAILED` when `failed`) into the lane's answer
    /// word on `stream`.
    pub fn ring_raise(
        &self,
        context: &Context,
        stream: &Stream,
        answer: *mut u64,
        launch: *const u64,
        failed: bool,
    ) -> Result<(), BackendError> {
        context.validate_stream(stream)?;
        let call = self
            .table
            .ring_raise
            .ok_or_else(|| BackendError::abi("qwen4.moe.ring extension is missing `ring_raise`"))?;
        let raw = KestrelMoeRingRaiseArgs {
            struct_size: kestrel_backend_abi::abi_size::<KestrelMoeRingRaiseArgs>(),
            flags: 0,
            answer: answer as u64,
            launch: launch as u64,
            failed: if failed {
                (KESTREL_MOE_RING_ANSWER_FAILED >> 63) as u32
            } else {
                0
            },
            reserved0: 0,
        };
        // SAFETY: context/stream are live handles; raw is fully initialized.
        let status = unsafe { call(context.raw_handle(), stream.raw_handle(), &raw) };
        check_backend_status("ring_raise", status)
    }
}

/// Arguments for one device ring publish.
pub struct RingRoutePublishArgs<'a> {
    pub hidden: TensorView<'a>,
    pub router_weight: &'a kestrel_backend::PreparedWeight,
    pub selected_idx: TensorView<'a>,
    pub selected_prob: TensorView<'a>,
    pub ring_ids: *mut i32,
    pub ring_prob: *mut f32,
    pub ring_launch: *const u64,
    pub ring_request: *mut u64,
    pub ring_violated: *mut u32,
    pub entries: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub norm_topk_prob: bool,
}

impl RingRoutePublishArgs<'_> {
    fn raw(&self) -> KestrelMoeRoutePublishArgs {
        let mut raw = KestrelMoeRoutePublishArgs {
            struct_size: kestrel_backend_abi::abi_size::<KestrelMoeRoutePublishArgs>(),
            flags: if self.norm_topk_prob {
                KESTREL_MOE_RING_FLAG_NORM_TOPK_PROB
            } else {
                0
            },
            hidden: self.hidden.raw_abi_view(),
            router_weight: core::ptr::null_mut(),
            selected_idx: self.selected_idx.raw_abi_view(),
            selected_prob: self.selected_prob.raw_abi_view(),
            ring_ids: self.ring_ids as u64,
            ring_prob: self.ring_prob as u64,
            ring_launch: self.ring_launch as u64,
            ring_request: self.ring_request as u64,
            ring_violated: self.ring_violated as u64,
            entries: self.entries,
            num_experts: self.num_experts,
            top_k: self.top_k,
            hidden_size: self.hidden_size,
            reserved0: 0,
            reserved1: 0,
        };
        raw.router_weight = self.router_weight.raw_handle();
        raw
    }
}

/// Arguments for one device wait on a flight slot.
pub struct RingWaitArgs {
    pub launch: *const u64,
    pub request: *const u64,
    pub answer: *const u64,
    pub pulse: *const u32,
    pub expired: *mut u64,
    pub violated: *mut u32,
}

impl RingWaitArgs {
    fn raw(&self) -> KestrelMoeRingWaitArgs {
        KestrelMoeRingWaitArgs {
            struct_size: kestrel_backend_abi::abi_size::<KestrelMoeRingWaitArgs>(),
            flags: 0,
            launch: self.launch as u64,
            request: self.request as u64,
            answer: self.answer as u64,
            pulse: self.pulse as u64,
            expired: self.expired as u64,
            violated: self.violated as u64,
            reserved0: 0,
            reserved1: 0,
        }
    }
}

#[allow(
    clippy::expect_used,
    reason = "The ABI extension name is a static ASCII C string"
)]
fn extension_name() -> &'static str {
    KESTREL_QWEN4_MOE_RING_EXT_NAME
        .to_str()
        .expect("qwen4.moe.ring extension name is valid UTF-8")
}

fn validate_ring_table(copied: &KestrelQwen4MoeRingExtensionV1) -> Result<(), String> {
    if copied.version != KESTREL_QWEN4_MOE_RING_EXT_VERSION {
        return Err(format!(
            "version {} does not match expected {KESTREL_QWEN4_MOE_RING_EXT_VERSION}",
            copied.version
        ));
    }
    if copied.moe_route_publish.is_none() {
        return Err("is missing function pointer `moe_route_publish`".to_string());
    }
    if copied.ring_wait.is_none() {
        return Err("is missing function pointer `ring_wait`".to_string());
    }
    if copied.ring_raise.is_none() {
        return Err("is missing function pointer `ring_raise`".to_string());
    }
    if copied.ring_support.is_none() {
        return Err("is missing function pointer `ring_support`".to_string());
    }
    if copied.ring_poke.is_none() {
        return Err("is missing function pointer `ring_poke`".to_string());
    }
    Ok(())
}

// ---- Ring ABI definitions (moved from lib.rs so lib.rs stays under the
// 800-line guardrail). Re-exported at the crate root in `lib.rs`.

pub const KESTREL_QWEN4_MOE_RING_EXT_NAME: &CStr = c"qwen4.moe.ring";
pub const KESTREL_QWEN4_MOE_RING_EXT_VERSION: u32 = 1;
pub const KESTREL_QWEN4_MOE_RING_EXT_V1_SIZE: u32 = 48;
pub const KESTREL_QWEN4_RING_SUPPORT_MAPPED: u32 = 1;
pub const KESTREL_MOE_RING_FLAG_NORM_TOPK_PROB: u32 = 1 << 0;
/// High bit of a flight answer: the host failed this step, so the payload is
/// garbage and the window must re-run from accepted state.
pub const KESTREL_MOE_RING_ANSWER_FAILED: u64 = 1 << 63;
/// One flight lane's byte stride: the two u64 words, pulse/violation words,
/// expiry word and launch word, padded to a full 128-byte cache line so
/// adjacent lanes never share one.
pub const KESTREL_MOE_RING_LANE_BYTES: u32 = 128;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMoeRoutePublishArgs {
    pub struct_size: u32,
    pub flags: u32,
    pub hidden: KestrelTensorView,
    pub router_weight: *mut KestrelPreparedWeight,
    pub selected_idx: KestrelTensorView,
    pub selected_prob: KestrelTensorView,
    pub ring_ids: u64,
    pub ring_prob: u64,
    /// Mapped words: `ring_launch` holds the current launch step (read by the
    /// kernels at run time), `ring_request` receives the released step, and
    /// `ring_violated` is cleared before the release.
    pub ring_launch: u64,
    pub ring_request: u64,
    pub ring_violated: u64,
    pub entries: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMoeRingWaitArgs {
    pub struct_size: u32,
    pub flags: u32,
    /// Mapped lane words. The wait kernel loads `request` with acquire
    /// semantics, returns when `request != step`, and otherwise spins until
    /// `answer` equals `step` or `step | ANSWER_FAILED`. `pulse` is incremented
    /// by the host heartbeat thread: if it stops advancing the kernel stores
    /// `step` into `expired` and returns (the host decides whether to re-run).
    /// `violated` is written non-zero when the lane state is impossible.
    pub launch: u64,
    pub request: u64,
    pub answer: u64,
    pub pulse: u64,
    pub expired: u64,
    pub violated: u64,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelMoeRingRaiseArgs {
    pub struct_size: u32,
    pub flags: u32,
    /// Mapped lane answer word the raise releases `step | failed_bit`.
    pub answer: u64,
    /// Mapped lane SLOT_LAUNCH word the raise reads `step` from.
    pub launch: u64,
    /// Non-zero to fail the step (`KESTREL_MOE_RING_ANSWER_FAILED >> 63`).
    pub failed: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelQwen4MoeRingExtensionV1 {
    pub struct_size: u32,
    pub version: u32,
    pub moe_route_publish: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMoeRoutePublishArgs,
        ) -> KestrelStatus,
    >,
    pub ring_wait: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMoeRingWaitArgs,
        ) -> KestrelStatus,
    >,
    pub ring_raise: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
            args: *const KestrelMoeRingRaiseArgs,
        ) -> KestrelStatus,
    >,
    pub ring_support: Option<
        unsafe extern "C" fn(context: *mut KestrelContext, out_flags: *mut u32) -> KestrelStatus,
    >,
    /// Enters the CUDA driver on `stream` once so device writes into mapped
    /// host memory become host-visible; never synchronizes.
    pub ring_poke: Option<
        unsafe extern "C" fn(
            context: *mut KestrelContext,
            stream: *mut KestrelStream,
        ) -> KestrelStatus,
    >,
}

impl KestrelQwen4MoeRingExtensionV1 {
    pub const fn new() -> Self {
        Self {
            struct_size: kestrel_backend_abi::abi_size::<Self>(),
            version: KESTREL_QWEN4_MOE_RING_EXT_VERSION,
            moe_route_publish: None,
            ring_wait: None,
            ring_raise: None,
            ring_support: None,
            ring_poke: None,
        }
    }
}
