use crate::consts::KestrelStatus;
use crate::types::{
    KestrelModelBatchArgs, KestrelModelBuffer, KestrelModelChatArgs, KestrelModelChatOutput,
    KestrelModelCreateArgs, KestrelModelDetokenizeArgs, KestrelModelEngine,
    KestrelModelOutputParser, KestrelModelParserArgs, KestrelModelParserOutput,
    KestrelModelParserPushArgs, KestrelModelPlugin, KestrelModelPluginInfo, KestrelModelProtocol,
    KestrelModelProtocolCreateArgs, KestrelModelRoundBatchArgs, KestrelModelStats,
    KestrelModelTokenBuffer, KestrelModelTokenizeArgs,
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KestrelModelApi {
    pub struct_size: u32,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub flags: u32,
    pub plugin_release:
        Option<unsafe extern "C" fn(plugin: *mut KestrelModelPlugin) -> KestrelStatus>,
    pub engine_create: Option<
        unsafe extern "C" fn(
            plugin: *mut KestrelModelPlugin,
            args: *const KestrelModelCreateArgs,
            engine_out: *mut *mut KestrelModelEngine,
        ) -> KestrelStatus,
    >,
    pub engine_destroy:
        Option<unsafe extern "C" fn(engine: *mut KestrelModelEngine) -> KestrelStatus>,
    pub engine_generate: Option<
        unsafe extern "C" fn(
            engine: *mut KestrelModelEngine,
            args: *const KestrelModelBatchArgs,
        ) -> KestrelStatus,
    >,
    pub engine_stats: Option<
        unsafe extern "C" fn(
            engine: *mut KestrelModelEngine,
            out: *mut KestrelModelStats,
        ) -> KestrelStatus,
    >,
    pub protocol_create: Option<
        unsafe extern "C" fn(
            plugin: *mut KestrelModelPlugin,
            args: *const KestrelModelProtocolCreateArgs,
            protocol_out: *mut *mut KestrelModelProtocol,
        ) -> KestrelStatus,
    >,
    pub protocol_destroy:
        Option<unsafe extern "C" fn(protocol: *mut KestrelModelProtocol) -> KestrelStatus>,
    pub protocol_model_info: Option<
        unsafe extern "C" fn(
            protocol: *mut KestrelModelProtocol,
            out: *mut KestrelModelBuffer,
        ) -> KestrelStatus,
    >,
    pub protocol_tokenize: Option<
        unsafe extern "C" fn(
            protocol: *mut KestrelModelProtocol,
            args: *const KestrelModelTokenizeArgs,
            out: *mut KestrelModelTokenBuffer,
        ) -> KestrelStatus,
    >,
    pub protocol_detokenize: Option<
        unsafe extern "C" fn(
            protocol: *mut KestrelModelProtocol,
            args: *const KestrelModelDetokenizeArgs,
            out: *mut KestrelModelBuffer,
        ) -> KestrelStatus,
    >,
    pub protocol_chat_render: Option<
        unsafe extern "C" fn(
            protocol: *mut KestrelModelProtocol,
            args: *const KestrelModelChatArgs,
            out: *mut KestrelModelChatOutput,
        ) -> KestrelStatus,
    >,
    pub protocol_output_parser_create: Option<
        unsafe extern "C" fn(
            protocol: *mut KestrelModelProtocol,
            args: *const KestrelModelParserArgs,
            parser_out: *mut *mut KestrelModelOutputParser,
            error_text: *mut KestrelModelBuffer,
        ) -> KestrelStatus,
    >,
    pub output_parser_destroy:
        Option<unsafe extern "C" fn(parser: *mut KestrelModelOutputParser) -> KestrelStatus>,
    pub output_parser_push: Option<
        unsafe extern "C" fn(
            parser: *mut KestrelModelOutputParser,
            args: *const KestrelModelParserPushArgs,
            out: *mut KestrelModelParserOutput,
        ) -> KestrelStatus,
    >,
    /// ABI minor 1: round-admission batch. Required from packages reporting
    /// `abi_minor >= 1`; `None` for minor 0 packages, which the host drives
    /// through [`Self::engine_generate`].
    pub engine_generate_round: Option<
        unsafe extern "C" fn(
            engine: *mut KestrelModelEngine,
            args: *const KestrelModelRoundBatchArgs,
        ) -> KestrelStatus,
    >,
}

pub type KestrelModelPluginQueryV1Fn = unsafe extern "C" fn(
    want_major: u32,
    want_minor: u32,
    out: *mut KestrelModelPluginInfo,
) -> KestrelStatus;

pub type KestrelModelPluginOpenV1Fn = unsafe extern "C" fn(
    abi_major: u32,
    abi_minor: u32,
    plugin_out: *mut *mut KestrelModelPlugin,
    api_out: *mut *const KestrelModelApi,
) -> KestrelStatus;
