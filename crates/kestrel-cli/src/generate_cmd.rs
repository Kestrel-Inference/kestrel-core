// SPDX-License-Identifier: Apache-2.0

use std::io;

use anyhow::{Context, Result, anyhow, bail};
use kestrel_backend::ModelPackage;
use kestrel_chat::DenseProtocol;
use kestrel_engine::{
    EngineConfig, GenerateOutput, GenerateRequest, LoadedEngine, MEDIA_KIND_IMAGE, RequestMedia,
    SamplingParams, SpecDecodeStats,
};
use kestrel_model_protocol::{ChatMediaInfo, ModelInfo, ModelProtocol, validate_chat_media_plans};
use serde_json::{Map, Value, json};

use crate::cli_args::{
    GenerateArgs, build_engine_config_from_parts, build_model_options, parse_prompt_ids,
};
use crate::stage_args::{StageSelection, resolve_stage_selection};
use crate::streaming::{StreamingTextPrinter, StreamingTokenIdPrinter};

const FALLBACK_CONTEXT_TOKENS: usize = 256;

struct PreparedPrompt {
    tokens: Vec<u32>,
    protocol: Option<Box<dyn ModelProtocol>>,
    media: Vec<RequestMedia>,
}

struct DecodedCliImage {
    media_index: u32,
    image: kestrel_vision::RgbImage,
    width: u32,
    height: u32,
    content_hash: u64,
}

pub(crate) fn run_generate_command(args: &GenerateArgs) -> Result<()> {
    let options = build_model_options(&args.model_options, args.vram_reserve_mb)?;
    let PreparedPrompt {
        tokens,
        protocol,
        media,
    } = prepare_prompt(args, &options)?;
    let info = protocol.as_deref().map(ModelProtocol::info).transpose()?;
    let config = build_engine_config(args, info.as_ref())?;
    let default_stops = info.map_or_else(Vec::new, |info| info.stop_token_ids);
    let request = build_generate_request(args, tokens, &default_stops, media, config.max_context)?;
    if args.stream {
        return run_streaming_engine(args, config, &request, protocol.as_deref(), &default_stops);
    }
    let (output, stats) = run_engine(args, config, &request)?;
    match protocol {
        Some(protocol) => print_decoded_text(protocol.as_ref(), &output.tokens)?,
        None => print_token_ids(&output.tokens),
    }
    print_spec_stats(stats);
    Ok(())
}

fn spec_stats_line(stats: SpecDecodeStats) -> Option<String> {
    if stats.draft_rounds == 0 {
        return None;
    }
    let accept_ratio = if stats.draft_proposed == 0 {
        0.0
    } else {
        stats.draft_accepted as f64 / stats.draft_proposed as f64
    };
    Some(format!(
        "spec: rounds={} proposed={} accepted={} accept_ratio={:.3} verified={} delivered={} trimmed={}",
        stats.draft_rounds,
        stats.draft_proposed,
        stats.draft_accepted,
        accept_ratio,
        stats.verified_tokens,
        stats.delivered_tokens,
        stats.trimmed_tokens
    ))
}

fn print_spec_stats(stats: SpecDecodeStats) {
    if let Some(line) = spec_stats_line(stats) {
        eprintln!("{line}");
    }
}

fn build_generate_request(
    args: &GenerateArgs,
    prompt_tokens: Vec<u32>,
    default_stop_tokens: &[u32],
    media: Vec<RequestMedia>,
    max_context: usize,
) -> Result<GenerateRequest> {
    let prompt_len = prompt_tokens.len();
    let remaining = max_context
        .checked_sub(prompt_len)
        .with_context(|| format!("prompt length {prompt_len} exceeds max_context {max_context}"))?;
    let max_new_tokens = args.max_new_tokens.unwrap_or(remaining);
    if max_new_tokens > remaining {
        bail!("max_new_tokens {max_new_tokens} exceeds remaining context {remaining}");
    }
    Ok(GenerateRequest {
        prompt: prompt_tokens,
        max_new_tokens,
        sampling: build_sampling_params(args),
        stop_tokens: merge_stop_tokens(default_stop_tokens, &args.stop_tokens),
        session_id: 0,
        thinking_budget: None,
        media,
    })
}

fn merge_stop_tokens(defaults: &[u32], explicit: &[u32]) -> Vec<u32> {
    let mut merged = Vec::with_capacity(defaults.len() + explicit.len());
    for &token in defaults.iter().chain(explicit) {
        if !merged.contains(&token) {
            merged.push(token);
        }
    }
    merged
}

fn build_engine_config(args: &GenerateArgs, info: Option<&ModelInfo>) -> Result<EngineConfig> {
    let max_context = match info.map_or(0, |info| info.context_length) {
        0 => args.max_context.unwrap_or(FALLBACK_CONTEXT_TOKENS),
        length => {
            let limit = usize::try_from(length).context("model context length exceeds usize")?;
            args.max_context.map_or(limit, |budget| budget.min(limit))
        }
    };
    if max_context == 0 {
        bail!("--max-context must be greater than zero");
    }
    build_engine_config_from_parts(
        crate::cli_args::EngineCapacity {
            max_context,
            max_sequences: args.max_sequences,
            block_size: args.block_size,
            kv_blocks: args.kv_blocks,
            vram_reserve_mb: args.vram_reserve_mb,
        },
        args.compute_dtype.as_deref(),
        &args.model_options,
    )
}

fn build_sampling_params(args: &GenerateArgs) -> SamplingParams {
    SamplingParams {
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        min_p: args.min_p,
        seed: args.seed,
    }
}

fn prepare_prompt(args: &GenerateArgs, options: &Map<String, Value>) -> Result<PreparedPrompt> {
    if !args.image.is_empty() {
        if args.prompt_ids.is_some() {
            bail!("--image cannot be used with --prompt-ids");
        }
        let Some(text) = args.prompt.as_deref() else {
            bail!("--image requires --prompt");
        };
        return encode_image_prompt(args, options, text);
    }
    match (&args.prompt_ids, &args.prompt) {
        (Some(ids), None) => Ok(PreparedPrompt {
            tokens: parse_prompt_ids(ids)?,
            protocol: None,
            media: Vec::new(),
        }),
        (None, Some(text)) => encode_text_prompt(args, options, text),
        (Some(_), Some(_)) => bail!("--prompt and --prompt-ids cannot be used together"),
        (None, None) => bail!("either --prompt or --prompt-ids is required"),
    }
}

fn encode_text_prompt(
    args: &GenerateArgs,
    options: &Map<String, Value>,
    text: &str,
) -> Result<PreparedPrompt> {
    if text.trim().is_empty() {
        bail!("prompt text must not be empty");
    }
    let protocol = load_protocol(args, options)?;
    let tokens = protocol
        .tokenize(text, false)
        .map_err(anyhow::Error::from)?;
    if tokens.is_empty() {
        bail!("prompt text produced no tokens");
    }
    Ok(PreparedPrompt {
        tokens,
        protocol: Some(protocol),
        media: Vec::new(),
    })
}

fn encode_image_prompt(
    args: &GenerateArgs,
    options: &Map<String, Value>,
    text: &str,
) -> Result<PreparedPrompt> {
    if text.trim().is_empty() {
        bail!("prompt text must not be empty");
    }
    let protocol = load_protocol(args, options)?;
    let mut images = Vec::with_capacity(args.image.len());
    for (index, path) in args.image.iter().enumerate() {
        let media_index = u32::try_from(index).context("image index does not fit in u32")?;
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read image {}", path.display()))?;
        let image = kestrel_vision::decode_image_bytes(&bytes, None)
            .with_context(|| format!("failed to decode image {}", path.display()))?;
        let width = u32::try_from(image.width).context("image width does not fit in u32")?;
        let height = u32::try_from(image.height).context("image height does not fit in u32")?;
        let content_hash = kestrel_vision::fnv1a_64_image(&image);
        images.push(DecodedCliImage {
            media_index,
            image,
            width,
            height,
            content_hash,
        });
    }
    let infos: Vec<ChatMediaInfo> = images
        .iter()
        .map(|image| ChatMediaInfo {
            media_index: image.media_index,
            kind: MEDIA_KIND_IMAGE,
            width: image.width,
            height: image.height,
            frame_count: 1,
            content_hash: image.content_hash,
        })
        .collect();
    let mut content = Vec::with_capacity(1 + images.len());
    content.push(json!({"type": "text", "text": text}));
    for _ in &images {
        content.push(json!({
            "type": "text",
            "text": kestrel_serve::media_parse::MEDIA_PLACEHOLDER
        }));
    }
    let mut request = Map::new();
    request.insert(
        "messages".to_owned(),
        json!([{"role": "user", "content": content}]),
    );
    let rendered = protocol
        .chat_render_with_media(&request, &infos)
        .map_err(anyhow::Error::from)?;
    validate_chat_media_plans(&infos, &rendered.media, rendered.tokens.len())
        .map_err(anyhow::Error::from)?;
    if rendered.tokens.is_empty() {
        bail!("prompt produced no tokens");
    }
    let mut remaining: Vec<Option<DecodedCliImage>> = images.into_iter().map(Some).collect();
    let mut media = Vec::with_capacity(rendered.media.len());
    for plan in &rendered.media {
        let position = remaining
            .iter()
            .position(|candidate| {
                candidate
                    .as_ref()
                    .is_some_and(|image| image.media_index == plan.media_index)
            })
            .ok_or_else(|| anyhow!("no decoded image for media_index {}", plan.media_index))?;
        let decoded = remaining[position]
            .take()
            .ok_or_else(|| anyhow!("decoded image {} used twice", plan.media_index))?;
        media.push(RequestMedia {
            media_index: plan.media_index,
            kind: MEDIA_KIND_IMAGE,
            width: decoded.width,
            height: decoded.height,
            frame_count: 1,
            content_hash: decoded.content_hash,
            grid_t: plan.grid_t,
            grid_h: plan.grid_h,
            grid_w: plan.grid_w,
            token_offset: plan.token_offset,
            token_count: plan.token_count,
            pixels: decoded.image.data,
            visual_token_positions: plan.visual_token_positions.clone(),
        });
    }
    Ok(PreparedPrompt {
        tokens: rendered.tokens,
        protocol: Some(protocol),
        media,
    })
}

fn load_protocol(
    args: &GenerateArgs,
    options: &Map<String, Value>,
) -> Result<Box<dyn ModelProtocol>> {
    if let Some(package_path) = args.model_package.as_deref() {
        let package = ModelPackage::load(package_path)?;
        let options_value = Value::Object(options.clone());
        let protocol = package.create_protocol(&args.model, Some(&options_value))?;
        return Ok(Box::new(protocol));
    }
    let protocol = DenseProtocol::load(&args.model)?;
    Ok(Box::new(protocol))
}

fn run_engine(
    args: &GenerateArgs,
    config: EngineConfig,
    request: &GenerateRequest,
) -> Result<(GenerateOutput, SpecDecodeStats)> {
    let mut engine = load_engine(args, config)?;
    let outputs = engine.generate_batch(std::slice::from_ref(request))?;
    let stats = engine.spec_stats();
    Ok((single_output(outputs)?, stats))
}

fn single_output(outputs: Vec<GenerateOutput>) -> Result<GenerateOutput> {
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("engine returned no output"))
}

fn run_streaming_engine(
    args: &GenerateArgs,
    config: EngineConfig,
    request: &GenerateRequest,
    protocol: Option<&dyn ModelProtocol>,
    stop_tokens: &[u32],
) -> Result<()> {
    let mut engine = load_engine(args, config)?;
    match protocol {
        Some(protocol) => stream_text_output(&mut engine, request, protocol, stop_tokens)?,
        None => stream_token_id_output(&mut engine, request)?,
    }
    print_spec_stats(engine.spec_stats());
    Ok(())
}

fn stream_text_output(
    engine: &mut LoadedEngine,
    request: &GenerateRequest,
    protocol: &dyn ModelProtocol,
    stop_tokens: &[u32],
) -> Result<()> {
    let mut printer = StreamingTextPrinter::new(stop_tokens.to_vec());
    let mut sink = io::stdout().lock();
    let mut failure: Option<anyhow::Error> = None;
    let decode = |tokens: &[u32]| -> Result<String> {
        protocol
            .detokenize(tokens, true)
            .map_err(anyhow::Error::from)
    };
    let outputs = engine.generate_batch_streaming(std::slice::from_ref(request), |_, token| {
        if failure.is_some() {
            return;
        }
        if let Err(error) = printer.push_token(token, &decode, &mut sink) {
            failure = Some(error);
        }
    })?;
    if let Some(error) = failure {
        return Err(error);
    }
    single_output(outputs)?;
    printer.finish(&mut sink)
}

fn stream_token_id_output(engine: &mut LoadedEngine, request: &GenerateRequest) -> Result<()> {
    let mut printer = StreamingTokenIdPrinter::new(io::stdout().lock());
    let mut failure: Option<anyhow::Error> = None;
    let outputs = engine.generate_batch_streaming(std::slice::from_ref(request), |_, token| {
        if failure.is_some() {
            return;
        }
        if let Err(error) = printer.push_token(token) {
            failure = Some(error);
        }
    })?;
    if let Some(error) = failure {
        return Err(error);
    }
    single_output(outputs)?;
    Ok(())
}

fn load_engine(args: &GenerateArgs, config: EngineConfig) -> Result<LoadedEngine> {
    let selection = resolve_stage_selection(
        args.plugin.as_deref(),
        &args.stage_plugin,
        args.device_index,
    )?;
    if let Some(package) = args.model_package.as_deref() {
        let backend = match selection {
            StageSelection::Single(backend) => backend,
            StageSelection::Stages(stage_backends) => {
                let [backend] = stage_backends.try_into().map_err(|_: Vec<_>| {
                    anyhow::anyhow!("model packages support exactly one backend stage")
                })?;
                backend
            }
        };
        return Ok(LoadedEngine::load_package(
            package,
            &backend,
            &args.model,
            config,
        )?);
    }
    match selection {
        StageSelection::Single(backend) => {
            let engine = LoadedEngine::load_with_device_index(
                &backend.plugin_path,
                backend.device_index,
                &args.model,
                config,
            )?;
            Ok(engine)
        }
        StageSelection::Stages(stage_backends) => {
            let engine = LoadedEngine::load_stages(&stage_backends, &args.model, config)?;
            Ok(engine)
        }
    }
}

fn print_token_ids(tokens: &[u32]) {
    let rendered: Vec<String> = tokens.iter().map(u32::to_string).collect();
    println!("{}", rendered.join(","));
}

fn print_decoded_text(protocol: &dyn ModelProtocol, tokens: &[u32]) -> Result<()> {
    let stop_token_ids = protocol.info().map_err(anyhow::Error::from)?.stop_token_ids;
    let stripped = strip_trailing_eos(tokens, &stop_token_ids);
    let text = protocol
        .detokenize(stripped, true)
        .map_err(anyhow::Error::from)?;
    println!("{text}");
    Ok(())
}

fn strip_trailing_eos<'a>(tokens: &'a [u32], eos_token_ids: &[u32]) -> &'a [u32] {
    let mut end = tokens.len();
    while end > 0 && eos_token_ids.contains(&tokens[end - 1]) {
        end -= 1;
    }
    &tokens[..end]
}

#[cfg(test)]
mod tests;
