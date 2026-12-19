use anyhow::{ensure, Result};

use crate::scheduler::GenerationRequest;

/// Lifecycle state of an inference request inside a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchRequestStatus {
    PrefillPending,
    DecodePending,
    Finished,
}

/// Per-request inference state.
///
/// Each request maintains its own token sequence and logical
/// position. This is metadata for batching; it does not yet
/// implement batched model execution or independent KV caches.
#[derive(Debug, Clone)]
pub struct BatchRequest {
    pub id: u64,

    /// Original prompt token IDs.
    pub prompt_tokens: Vec<u32>,

    /// Generated token IDs, excluding EOS.
    pub generated_tokens: Vec<u32>,

    /// Maximum number of generated tokens.
    pub max_new_tokens: usize,

    /// Number of tokens already processed by the model.
    pub current_position: usize,

    /// Number of generated tokens already processed by the model.
    processed_generated_tokens: usize,

    /// Whether the prompt prefill has completed.
    prefill_processed: bool,

    /// Whether generation has ended.
    finished: bool,
}

impl BatchRequest {
    /// Create inference state from a scheduled request.
    pub fn new(request: GenerationRequest, prompt_tokens: Vec<u32>) -> Result<Self> {
        ensure!(
            !prompt_tokens.is_empty(),
            "Prompt token sequence cannot be empty"
        );

        ensure!(
            request.max_new_tokens > 0,
            "max_new_tokens must be greater than zero"
        );

        Ok(Self {
            id: request.id,
            prompt_tokens,
            generated_tokens: Vec::new(),
            max_new_tokens: request.max_new_tokens,
            current_position: 0,
            processed_generated_tokens: 0,
            prefill_processed: false,
            finished: false,
        })
    }

    /// Return the prompt tokens that need prefill processing.
    pub fn prefill_tokens(&self) -> Option<&[u32]> {
        if self.prefill_processed || self.finished {
            return None;
        }

        Some(&self.prompt_tokens)
    }

    /// Mark the prompt as successfully processed by the model.
    pub fn mark_prefill_processed(&mut self) -> Result<()> {
        ensure!(
            !self.prefill_processed,
            "Prompt prefill has already been processed"
        );

        ensure!(
            !self.finished,
            "Cannot process prefill for a finished request"
        );

        self.current_position = self.prompt_tokens.len();
        self.prefill_processed = true;

        Ok(())
    }

    /// Return the next generated token that needs model processing.
    ///
    /// The token is returned only after prefill and before it has
    /// been processed by the model.
    pub fn next_decode_token(&self) -> Option<u32> {
        if !self.prefill_processed || self.finished {
            return None;
        }

        self.generated_tokens
            .get(self.processed_generated_tokens)
            .copied()
    }

    /// Mark the pending generated token as processed.
    pub fn mark_decode_processed(&mut self) -> Result<()> {
        ensure!(
            self.prefill_processed,
            "Prompt prefill must complete before decoding"
        );

        ensure!(!self.finished, "Cannot decode a finished request");

        ensure!(
            self.processed_generated_tokens < self.generated_tokens.len(),
            "No pending generated token to process"
        );

        self.processed_generated_tokens += 1;
        self.current_position += 1;

        Ok(())
    }

    /// Record a token predicted by the model.
    ///
    /// EOS is not added to generated_tokens.
    /// Returns true when generation is finished.
    pub fn push_generated_token(&mut self, token: u32, eos_token_id: Option<u32>) -> Result<bool> {
        ensure!(
            self.prefill_processed,
            "Cannot generate before prompt prefill"
        );

        ensure!(!self.finished, "Request has already finished");

        if Some(token) == eos_token_id {
            self.finished = true;
            return Ok(true);
        }

        self.generated_tokens.push(token);

        if self.generated_tokens.len() >= self.max_new_tokens {
            self.finished = true;
        }

        Ok(self.finished)
    }

    pub fn status(&self) -> BatchRequestStatus {
        if self.finished {
            BatchRequestStatus::Finished
        } else if !self.prefill_processed {
            BatchRequestStatus::PrefillPending
        } else {
            BatchRequestStatus::DecodePending
        }
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn remaining_tokens(&self) -> usize {
        self.max_new_tokens
            .saturating_sub(self.generated_tokens.len())
    }

    pub fn generated_token_count(&self) -> usize {
        self.generated_tokens.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_request(max_new_tokens: usize) -> BatchRequest {
        let request = GenerationRequest {
            id: 1,
            prompt: "Explain neural networks".to_string(),
            max_new_tokens,
        };

        BatchRequest::new(request, vec![10, 20, 30]).unwrap()
    }

    #[test]
    fn initializes_request_state() {
        let request = create_request(10);

        assert_eq!(request.id, 1);
        assert_eq!(request.current_position, 0);
        assert_eq!(request.generated_token_count(), 0);
        assert_eq!(request.status(), BatchRequestStatus::PrefillPending);
    }

    #[test]
    fn returns_prompt_for_prefill() {
        let request = create_request(10);

        assert_eq!(request.prefill_tokens(), Some(&[10, 20, 30][..]));
    }

    #[test]
    fn tracks_prefill_position() {
        let mut request = create_request(10);

        request.mark_prefill_processed().unwrap();

        assert_eq!(request.current_position, 3);
        assert_eq!(request.prefill_tokens(), None);
        assert_eq!(request.status(), BatchRequestStatus::DecodePending);
    }

    #[test]
    fn tracks_generated_tokens() {
        let mut request = create_request(10);

        request.mark_prefill_processed().unwrap();

        assert!(!request.push_generated_token(100, Some(999)).unwrap());
        assert_eq!(request.generated_tokens, vec![100]);

        assert_eq!(request.next_decode_token(), Some(100));

        request.mark_decode_processed().unwrap();

        assert_eq!(request.current_position, 4);
        assert_eq!(request.next_decode_token(), None);
    }

    #[test]
    fn finishes_on_eos() {
        let mut request = create_request(10);

        request.mark_prefill_processed().unwrap();

        assert!(request.push_generated_token(999, Some(999)).unwrap());
        assert!(request.is_finished());
        assert!(request.generated_tokens.is_empty());
        assert_eq!(request.status(), BatchRequestStatus::Finished);
    }

    #[test]
    fn finishes_at_generation_limit() {
        let mut request = create_request(2);

        request.mark_prefill_processed().unwrap();

        assert!(!request.push_generated_token(100, Some(999)).unwrap());
        assert!(request.push_generated_token(101, Some(999)).unwrap());

        assert_eq!(request.generated_tokens, vec![100, 101]);
        assert_eq!(request.remaining_tokens(), 0);
        assert!(request.is_finished());
    }

    #[test]
    fn rejects_decode_before_prefill() {
        let mut request = create_request(10);

        assert!(request.mark_decode_processed().is_err());
    }

    #[test]
    fn rejects_empty_prompt_tokens() {
        let scheduled = GenerationRequest {
            id: 1,
            prompt: "Hello".to_string(),
            max_new_tokens: 10,
        };

        assert!(BatchRequest::new(scheduled, vec![]).is_err());
    }
}
