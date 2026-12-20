// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use kestrel_model_protocol::{
    ChatMediaInfo, ChatRenderResult, GenerationDefaultsDto, ModelInfo, ModelProtocol, OutputEvent,
    OutputParser, OutputParserOptions, ParserOutput, ProtocolError,
};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::http::AppState;
use crate::metrics::MetricsState;
use crate::worker::Job;

#[derive(Clone, Default)]
pub(crate) struct FakeParserPlan {
    pub token_events: HashMap<u32, Vec<OutputEvent>>,
    pub final_events: Vec<OutputEvent>,
    pub stop_on_token: Option<u32>,
    pub has_tool_calls: bool,
    pub push_error: Option<ProtocolError>,
}

impl FakeParserPlan {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_token_events(mut self, token: u32, events: Vec<OutputEvent>) -> Self {
        self.token_events.insert(token, events);
        self
    }

    pub(crate) fn with_final_events(mut self, events: Vec<OutputEvent>) -> Self {
        self.final_events = events;
        self
    }

    pub(crate) fn with_stop_on_token(mut self, token: u32) -> Self {
        self.stop_on_token = Some(token);
        self
    }

    pub(crate) fn with_has_tool_calls(mut self, has_tool_calls: bool) -> Self {
        self.has_tool_calls = has_tool_calls;
        self
    }

    pub(crate) fn with_push_error(mut self, error: ProtocolError) -> Self {
        self.push_error = Some(error);
        self
    }
}

struct FakeParser {
    plan: FakeParserPlan,
    stopped: bool,
    final_emitted: bool,
}

impl FakeParser {
    fn new(plan: FakeParserPlan) -> Self {
        Self {
            plan,
            stopped: false,
            final_emitted: false,
        }
    }
}

impl OutputParser for FakeParser {
    fn push(&mut self, tokens: &[u32], final_flush: bool) -> Result<ParserOutput, ProtocolError> {
        if let Some(error) = &self.plan.push_error {
            return Err(error.clone());
        }
        let mut events = Vec::new();
        if !self.stopped {
            for &token in tokens {
                if let Some(token_events) = self.plan.token_events.get(&token) {
                    events.extend(token_events.iter().cloned());
                }
                if self.plan.stop_on_token == Some(token) {
                    self.stopped = true;
                    break;
                }
            }
            if final_flush && !self.stopped && !self.final_emitted {
                events.extend(self.plan.final_events.iter().cloned());
                self.final_emitted = true;
            }
        }
        let has_tool_calls = events
            .iter()
            .any(|event| matches!(event, OutputEvent::ToolCalls { calls } if !calls.is_empty()))
            || (self.plan.has_tool_calls && final_flush);
        Ok(ParserOutput {
            events,
            stopped: self.stopped,
            has_tool_calls,
        })
    }
}

#[derive(Default)]
pub(crate) struct FakeCapture {
    pub chat_requests: Vec<Map<String, Value>>,
    pub chat_media_requests: Vec<(Map<String, Value>, Vec<ChatMediaInfo>)>,
    pub parser_options: Vec<OutputParserOptions>,
    pub tokenize_calls: Vec<(String, bool)>,
}

#[derive(Clone)]
enum FakeChatRender {
    Result(ChatRenderResult),
    Error(ProtocolError),
}

#[derive(Clone)]
enum FakeTokenize {
    Result(Vec<u32>),
    Error(ProtocolError),
}

pub(crate) struct FakeProtocol {
    info: ModelInfo,
    capture: Arc<Mutex<FakeCapture>>,
    chat_render: FakeChatRender,
    tokenize: FakeTokenize,
    parser_create_error: Option<ProtocolError>,
    parser_plan: FakeParserPlan,
}

pub(crate) fn fake_info() -> ModelInfo {
    ModelInfo {
        model_family: "fake".to_string(),
        architecture: "fake".to_string(),
        vocab_size: 256,
        context_length: 4096,
        defaults: GenerationDefaultsDto::default(),
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        capabilities: Vec::new(),
    }
}

pub(crate) fn default_chat_render(tokens: Vec<u32>) -> ChatRenderResult {
    ChatRenderResult {
        tokens,
        open_thinking: false,
        thinking_budget_max: None,
        thinking_close_token_id: None,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        media: Vec::new(),
    }
}

impl FakeProtocol {
    pub(crate) fn new(info: ModelInfo) -> Self {
        Self {
            info,
            capture: Arc::new(Mutex::new(FakeCapture::default())),
            chat_render: FakeChatRender::Result(default_chat_render(vec![20, 21])),
            tokenize: FakeTokenize::Result(vec![1]),
            parser_create_error: None,
            parser_plan: FakeParserPlan::default(),
        }
    }

    pub(crate) fn capture(&self) -> Arc<Mutex<FakeCapture>> {
        Arc::clone(&self.capture)
    }

    pub(crate) fn with_chat_render_result(mut self, result: ChatRenderResult) -> Self {
        self.chat_render = FakeChatRender::Result(result);
        self
    }

    pub(crate) fn with_chat_render_error(mut self, error: ProtocolError) -> Self {
        self.chat_render = FakeChatRender::Error(error);
        self
    }

    pub(crate) fn with_tokenize_result(mut self, tokens: Vec<u32>) -> Self {
        self.tokenize = FakeTokenize::Result(tokens);
        self
    }

    pub(crate) fn with_tokenize_error(mut self, error: ProtocolError) -> Self {
        self.tokenize = FakeTokenize::Error(error);
        self
    }

    pub(crate) fn with_parser_plan(mut self, plan: FakeParserPlan) -> Self {
        self.parser_plan = plan;
        self
    }

    pub(crate) fn with_parser_create_error(mut self, error: ProtocolError) -> Self {
        self.parser_create_error = Some(error);
        self
    }
}

impl ModelProtocol for FakeProtocol {
    fn info(&self) -> Result<ModelInfo, ProtocolError> {
        Ok(self.info.clone())
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, ProtocolError> {
        self.capture
            .lock()
            .expect("lock fake capture")
            .tokenize_calls
            .push((text.to_string(), add_special));
        match &self.tokenize {
            FakeTokenize::Result(tokens) => Ok(tokens.clone()),
            FakeTokenize::Error(error) => Err(error.clone()),
        }
    }

    fn detokenize(&self, _tokens: &[u32], _skip_special: bool) -> Result<String, ProtocolError> {
        Ok(String::new())
    }

    fn chat_render(&self, request: &Map<String, Value>) -> Result<ChatRenderResult, ProtocolError> {
        self.capture
            .lock()
            .expect("lock fake capture")
            .chat_requests
            .push(request.clone());
        match &self.chat_render {
            FakeChatRender::Result(result) => Ok(result.clone()),
            FakeChatRender::Error(error) => Err(error.clone()),
        }
    }

    fn chat_render_with_media(
        &self,
        request: &Map<String, Value>,
        media: &[ChatMediaInfo],
    ) -> Result<ChatRenderResult, ProtocolError> {
        {
            let mut capture = self.capture.lock().expect("lock fake capture");
            capture.chat_requests.push(request.clone());
            capture
                .chat_media_requests
                .push((request.clone(), media.to_vec()));
        }
        match &self.chat_render {
            FakeChatRender::Result(result) => Ok(result.clone()),
            FakeChatRender::Error(error) => Err(error.clone()),
        }
    }

    fn create_output_parser(
        &self,
        options: &OutputParserOptions,
    ) -> Result<Box<dyn OutputParser>, ProtocolError> {
        self.capture
            .lock()
            .expect("lock fake capture")
            .parser_options
            .push(options.clone());
        if let Some(error) = &self.parser_create_error {
            return Err(error.clone());
        }
        Ok(Box::new(FakeParser::new(self.parser_plan.clone())))
    }
}

pub(crate) fn state_with_fake(
    protocol: FakeProtocol,
    model_name: &str,
    max_context: usize,
) -> (
    AppState,
    mpsc::UnboundedReceiver<Job>,
    Arc<Mutex<FakeCapture>>,
) {
    let capture = protocol.capture();
    let model_info = protocol.info().expect("fake model info");
    let (service, receiver) = mpsc::unbounded_channel();
    let state = AppState {
        service,
        protocol: Arc::new(protocol),
        model_info,
        model_name: Arc::from(model_name),
        max_context,
        metrics: MetricsState::new(),
        counter: Arc::new(AtomicU64::new(0)),
        api_key: None,
    };
    (state, receiver, capture)
}
