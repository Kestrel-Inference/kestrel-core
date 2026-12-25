// SPDX-License-Identifier: Apache-2.0

//! Forced closing-token budget for prompts rendered with an open thinking tag.
//!
//! While a request is inside its thinking channel, tokens are sampled normally
//! until `max_tokens` thinking tokens have been emitted; the next token is then
//! forced to the model's closing thinking token. Once the closing token is
//! emitted the budget is inactive.

use std::ops::ControlFlow;

use crate::types::{FinishReason, GenerateRequest, ThinkingBudget};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThinkingState {
    pub active: bool,
    pub generated: usize,
}

impl ThinkingState {
    pub fn new(budget: Option<ThinkingBudget>) -> Self {
        Self {
            active: budget.is_some(),
            generated: 0,
        }
    }

    pub fn forced_token(&self, budget: Option<ThinkingBudget>) -> Option<u32> {
        match budget {
            Some(budget) if self.active && self.generated >= budget.max_tokens => {
                Some(budget.close_token)
            }
            _ => None,
        }
    }

    pub fn constrain_next(&self, budget: Option<ThinkingBudget>, sampled: u32) -> u32 {
        self.forced_token(budget).unwrap_or(sampled)
    }

    pub fn observe(&mut self, budget: Option<ThinkingBudget>, token: u32) {
        let Some(budget) = budget else {
            return;
        };
        if !self.active {
            return;
        }
        if token == budget.close_token {
            self.active = false;
        } else {
            self.generated = self.generated.saturating_add(1);
        }
    }

    pub fn constrain_step(
        budget: Option<ThinkingBudget>,
        state: &mut ThinkingState,
        sampled: u32,
    ) -> u32 {
        let token = state.constrain_next(budget, sampled);
        state.observe(budget, token);
        token
    }
}

/// Sequential single-request token accumulation shared by one-by-one model
/// loops: constrains the thinking budget, notifies the streaming callback,
/// records the token, and reports stop-token / length termination.
pub struct TokenStream<'a, F> {
    pub request: &'a GenerateRequest,
    pub thinking: ThinkingState,
    pub tokens: Vec<u32>,
    request_index: usize,
    on_token: &'a mut F,
}

impl<'a, F: FnMut(usize, u32)> TokenStream<'a, F> {
    pub fn new(request_index: usize, request: &'a GenerateRequest, on_token: &'a mut F) -> Self {
        Self {
            request,
            thinking: ThinkingState::new(request.thinking_budget),
            tokens: Vec::new(),
            request_index,
            on_token,
        }
    }

    pub fn accept(&mut self, sampled: u32) -> ControlFlow<FinishReason, u32> {
        let request = self.request;
        let token = self
            .thinking
            .constrain_next(request.thinking_budget, sampled);
        self.thinking.observe(request.thinking_budget, token);
        (self.on_token)(self.request_index, token);
        self.tokens.push(token);
        if request.stop_tokens.contains(&token) {
            ControlFlow::Break(FinishReason::StopToken)
        } else if self.tokens.len() >= request.max_new_tokens {
            ControlFlow::Break(FinishReason::Length)
        } else {
            ControlFlow::Continue(token)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ThinkingState;

    use crate::types::ThinkingBudget;

    const BUDGET: ThinkingBudget = ThinkingBudget {
        max_tokens: 2,
        close_token: 9,
    };

    #[test]
    fn budget_forces_close_after_max_tokens_and_then_stays_inactive() {
        let mut state = ThinkingState::new(Some(BUDGET));
        assert_eq!(
            ThinkingState::constrain_step(Some(BUDGET), &mut state, 5),
            5
        );
        assert_eq!(
            ThinkingState::constrain_step(Some(BUDGET), &mut state, 6),
            6
        );
        assert_eq!(
            ThinkingState::constrain_step(Some(BUDGET), &mut state, 7),
            9
        );
        assert!(!state.active);
        assert_eq!(
            ThinkingState::constrain_step(Some(BUDGET), &mut state, 8),
            8
        );
    }

    #[test]
    fn natural_close_token_ends_thinking_before_budget() {
        let mut state = ThinkingState::new(Some(BUDGET));
        assert_eq!(
            ThinkingState::constrain_step(Some(BUDGET), &mut state, 9),
            9
        );
        assert!(!state.active);
        assert_eq!(state.generated, 0);
    }

    #[test]
    fn zero_budget_forces_close_immediately_and_missing_budget_is_noop() {
        let zero = ThinkingBudget {
            max_tokens: 0,
            close_token: 9,
        };
        let mut state = ThinkingState::new(Some(zero));
        assert_eq!(ThinkingState::constrain_step(Some(zero), &mut state, 5), 9);
        assert!(!state.active);

        let mut none = ThinkingState::new(None);
        assert_eq!(ThinkingState::constrain_step(None, &mut none, 5), 5);
        assert!(!none.active);
    }
}
