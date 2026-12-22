
use crate::batch::BatchRequest;
use crate::scheduler::GenerationRequest;
use crate::utils::{decode_tokens, encode_prompt, validate_generation_params};
use anyhow::{Context, Result};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_qwen2::ModelWeights;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use tokenizers::Tokenizer;

/// Maintains the generation progress of one active request.
#[derive(Debug, Clone)]
pub struct GenerationState {
    pub seq_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub max_new_tokens: usize,

    pub next_token: Option<u32>,
    pub finished: bool,
}
/// Owns the model and tokenizer for inference.
pub struct InferenceEngine {
    model: ModelWeights,
    tokenizer: Tokenizer,
    device: Device,
    eos_token_id: Option<u32>,
}

impl InferenceEngine {
    /// Load a quantized Qwen2 model from a GGUF file.
    pub fn new<P: AsRef<Path>>(model_path: P, tokenizer_path: P) -> Result<Self> {
        let device = Device::Cpu;

        // Load GGUF model.
        let mut file =
            File::open(model_path.as_ref()).context("Failed to open GGUF model")?;

        let content =
            gguf_file::Content::read(&mut file)
                .context("Failed to read GGUF model metadata")?;

        let model = ModelWeights::from_gguf(content, &mut file, &device)
            .context("Failed to initialize Qwen2 model")?;

        // Load tokenizer.
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(anyhow::Error::msg)
            .context("Failed to load tokenizer")?;

        // Qwen2-Instruct end-of-turn token.
        let eos_token_id = tokenizer.token_to_id("<|im_end|>");

        Ok(Self {
            model,
            tokenizer,
            device,
            eos_token_id,
        })
    }

    /// Convert scheduled requests into per-request inference states.
    pub fn prepare_batch_requests(
        &self,
        requests: &[GenerationRequest],
    ) -> Result<Vec<BatchRequest>> {
        anyhow::ensure!(
            !requests.is_empty(),
            "Cannot prepare an empty request batch"
        );

        let mut batch_requests = Vec::with_capacity(requests.len());

        for request in requests {
            let prompt_tokens = encode_prompt(&self.tokenizer, &request.prompt)
                .with_context(|| {
                    format!("Failed to tokenize request {}", request.id)
                })?;

            anyhow::ensure!(
                !prompt_tokens.is_empty(),
                "Request {} produced no prompt tokens",
                request.id
            );

            let batch_request =
                BatchRequest::new(request.clone(), prompt_tokens)
                    .with_context(|| {
                        format!("Failed to prepare request {}", request.id)
                    })?;

            batch_requests.push(batch_request);
        }

        Ok(batch_requests)
    }

    /// Tokenize a prompt for the inference worker.
    pub fn encode_prompt_tokens(&self, prompt: &str) -> Result<Vec<u32>> {
        encode_prompt(&self.tokenizer, prompt)
    }

    /// Decode generated token IDs into text.
    pub fn decode_token_ids(&self, tokens: &[u32]) -> Result<String> {
        decode_tokens(&self.tokenizer, tokens)
    }

    /// Release the KV cache belonging to one request.
    pub fn clear_request_cache(&mut self, seq_id: u64) {
        self.model.clear_request_kv_cache(seq_id);
    }

    /// Generate responses for a batch using one shared token limit.
    pub fn generate_batch(
        &mut self,
        prompts: &[String],
        max_new_tokens: usize,
    ) -> Result<Vec<String>> {
        let limits = vec![max_new_tokens; prompts.len()];
        self.generate_batch_with_limits(prompts, &limits)
    }

    /// Generate responses with independent token limits.
    pub fn generate_batch_with_limits(
        &mut self,
        prompts: &[String],
        token_limits: &[usize],
    ) -> Result<Vec<String>> {
        let mut token_rows = Vec::with_capacity(prompts.len());

        for prompt in prompts {
            token_rows.push(encode_prompt(&self.tokenizer, prompt)?);
        }

        let seq_ids: Vec<u64> =
            (0..token_rows.len()).map(|i| i as u64).collect();

        let (generated, _) = self.generate_batch_token_ids(
            &token_rows,
            token_limits,
            &seq_ids,
        )?;

        generated
            .iter()
            .map(|tokens| decode_tokens(&self.tokenizer, tokens))
            .collect()
    }

    /// Process the prompts of a batch and initialize their generation states.
    pub fn prefill_batch(
        &mut self,
        token_rows: &[Vec<u32>],
        token_limits: &[usize],
        seq_ids: &[u64],
    ) -> Result<Vec<GenerationState>> {
        let batch_size = token_rows.len();

        anyhow::ensure!(batch_size > 0, "Batch cannot be empty");
        anyhow::ensure!(
            batch_size == token_limits.len() && batch_size == seq_ids.len(),
            "Batch inputs must have matching lengths"
        );

        let prompt_len = token_rows[0].len();

        anyhow::ensure!(prompt_len > 0, "Prompt cannot be empty");
        anyhow::ensure!(
            token_rows.iter().all(|row| row.len() == prompt_len),
            "All prompts must have equal lengths"
        );

        for &limit in token_limits {
            validate_generation_params(limit, 0.0, 1.0)?;
        }

        // Start with clean KV caches for these requests.
        for &seq_id in seq_ids {
            self.model.clear_request_kv_cache(seq_id);
        }

        // Flatten the prompts into one tensor.
        let flat_tokens: Vec<u32> = token_rows
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();

        let input = Tensor::new(flat_tokens.as_slice(), &self.device)?
            .reshape((batch_size, prompt_len))?;

        // Process all prompts in one model forward pass.
        let logits = self.model.forward(&input, 0, seq_ids)?;

        // Create an independent generation state for every request.
        let mut states = Vec::with_capacity(batch_size);

        for row in 0..batch_size {
            let row_logits = logits.narrow(0, row, 1)?.squeeze(0)?;

            let token = row_logits
                .argmax(0)?
                .to_scalar::<u32>()?;

            let finished = Some(token) == self.eos_token_id;

            states.push(GenerationState {
                seq_id: seq_ids[row],
                prompt_tokens: token_rows[row].clone(),
                generated_tokens: Vec::new(),
                max_new_tokens: token_limits[row],
                next_token: if finished { None } else { Some(token) },
                finished,
            });
        }

        Ok(states)
    }

    /// Generate exactly one token for each active request.
    pub fn decode_batch_step(
        &mut self,
        states: &mut [GenerationState],
    ) -> Result<()> {
        let mut active_indices = Vec::new();
        let mut active_tokens = Vec::new();
        let mut active_seq_ids = Vec::new();
        let mut decode_position = None;

        for (index, state) in states.iter_mut().enumerate() {
            if state.finished {
                continue;
            }

            let Some(token) = state.next_token.take() else {
                state.finished = true;
                continue;
            };

            // EOS ends generation and is not included in the output.
            if Some(token) == self.eos_token_id {
                state.finished = true;
                continue;
            }

            state.generated_tokens.push(token);

            // Stop when this request reaches its token limit.
            if state.generated_tokens.len() >= state.max_new_tokens {
                state.finished = true;
                continue;
            }

            let position =
                state.prompt_tokens.len() + state.generated_tokens.len() - 1;

            // All requests in this decode batch must share a position.
            if let Some(expected) = decode_position {
                anyhow::ensure!(
                    position == expected,
                    "Decode batch contains requests at different positions"
                );
            } else {
                decode_position = Some(position);
            }

            active_indices.push(index);
            active_tokens.push(token);
            active_seq_ids.push(state.seq_id);
        }

        if active_indices.is_empty() {
            return Ok(());
        }

        let input = Tensor::new(
            active_tokens.as_slice(),
            &self.device,
        )?
        .reshape((active_indices.len(), 1))?;

        let logits = self.model.forward(
            &input,
            decode_position.unwrap(),
            &active_seq_ids,
        )?;

        for (row, &state_index) in active_indices.iter().enumerate() {
            let row_logits = logits.narrow(0, row, 1)?.squeeze(0)?;

            let token = row_logits
                .argmax(0)?
                .to_scalar::<u32>()?;

            states[state_index].next_token = Some(token);
        }

        Ok(())
    }

    fn generate_batch_token_ids(
        &mut self,
        token_rows: &[Vec<u32>],
        token_limits: &[usize],
        seq_ids: &[u64],
    ) -> Result<(Vec<Vec<u32>>, Vec<bool>)> {
        let batch_size = token_rows.len();

        anyhow::ensure!(batch_size > 0, "Batch cannot be empty");

        anyhow::ensure!(
            batch_size == token_limits.len(),
            "Each prompt must have a corresponding token limit"
        );

        anyhow::ensure!(
            batch_size == seq_ids.len(),
            "Each request must have a corresponding sequence ID"
        );

        let prompt_len = token_rows[0].len();

        anyhow::ensure!(prompt_len > 0, "Prompt cannot be empty");

        // This method processes equal-length prompts together.
        anyhow::ensure!(
            token_rows.iter().all(|row| row.len() == prompt_len),
            "All prompts in a batch must have equal lengths"
        );

        for &limit in token_limits {
            validate_generation_params(limit, 0.0, 1.0)?;
        }

        // Start with clean caches for all requests.
        for &seq_id in seq_ids {
            self.model.clear_request_kv_cache(seq_id);
        }

        let mut all_generated = vec![Vec::new(); batch_size];
        let mut all_finished = vec![false; batch_size];

        // --------------------------------
        // 1. BATCHED PREFILL
        // --------------------------------

        let flat_tokens: Vec<u32> = token_rows
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();

        let input = Tensor::new(flat_tokens.as_slice(), &self.device)?
            .reshape((batch_size, prompt_len))?;

        // One model forward pass for all prompts.
        let logits = self.model.forward(&input, 0, seq_ids)?;

        // Extract the first predicted token for every request.
        let mut next_tokens = Vec::with_capacity(batch_size);

        for row in 0..batch_size {
            let row_logits = logits.narrow(0, row, 1)?.squeeze(0)?;

            let token = row_logits
                .argmax(0)?
                .to_scalar::<u32>()?;

            next_tokens.push(Some(token));
        }

        // --------------------------------
        // 2. BATCHED DECODE
        // --------------------------------

        let max_tokens = *token_limits.iter().max().unwrap();

        for position in 0..max_tokens {
            let mut active_indices = Vec::new();
            let mut active_tokens = Vec::new();
            let mut active_seq_ids = Vec::new();

            // Collect requests that still need another token.
            for index in 0..batch_size {
                let Some(token) = next_tokens[index] else {
                    continue;
                };

                if Some(token) == self.eos_token_id {
                    all_finished[index] = true;
                    next_tokens[index] = None;
                    continue;
                }

                all_generated[index].push(token);

                if all_generated[index].len() >= token_limits[index] {
                    all_finished[index] = true;
                    next_tokens[index] = None;
                    continue;
                }

                active_indices.push(index);
                active_tokens.push(token);
                active_seq_ids.push(seq_ids[index]);
            }

            // Stop when every request has finished.
            if active_indices.is_empty() {
                break;
            }

            // Create a batch containing one new token per active request.
            let active_batch_size = active_indices.len();

            let input = Tensor::new(
                active_tokens.as_slice(),
                &self.device,
            )?
            .reshape((active_batch_size, 1))?;

            // One decode forward pass for all active requests.
            let logits = self.model.forward(
                &input,
                prompt_len + position,
                &active_seq_ids,
            )?;

            // Get the next predicted token for each active request.
            for (row, &request_index) in active_indices.iter().enumerate() {
                let row_logits = logits.narrow(0, row, 1)?.squeeze(0)?;

                let token = row_logits
                    .argmax(0)?
                    .to_scalar::<u32>()?;

                next_tokens[request_index] = Some(token);
            }
        }

        // Release caches after generation.
        for &seq_id in seq_ids {
            self.model.clear_request_kv_cache(seq_id);
        }

        Ok((all_generated, all_finished))
    }


    /// Generate responses directly from BatchRequest objects.
    pub fn generate_batch_requests(
        &mut self,
        requests: &mut [BatchRequest],
    ) -> Result<Vec<String>> {
        anyhow::ensure!(!requests.is_empty(), "Batch cannot be empty");

        for request in requests.iter() {
            anyhow::ensure!(
                request.status()
                    == crate::batch::BatchRequestStatus::PrefillPending,
                "All requests must be waiting for prefill"
            );
        }

        // Group request indices by prompt length.
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

        for (index, request) in requests.iter().enumerate() {
            groups
                .entry(request.prompt_tokens.len())
                .or_default()
                .push(index);
        }

        // Preserve each request's output at its original index.
        let mut outputs = vec![String::new(); requests.len()];

        for indices in groups.values() {
            let token_rows: Vec<Vec<u32>> = indices
                .iter()
                .map(|&index| requests[index].prompt_tokens.clone())
                .collect();

            let token_limits: Vec<usize> = indices
                .iter()
                .map(|&index| requests[index].max_new_tokens)
                .collect();

            // Use the actual scheduler request IDs.
            let seq_ids: Vec<u64> = indices
                .iter()
                .map(|&index| requests[index].id)
                .collect();

            let (generated, finished) = self.generate_batch_token_ids(
                &token_rows,
                &token_limits,
                &seq_ids,
            )?;

            for (group_index, &request_index) in indices.iter().enumerate() {
                let request = &mut requests[request_index];

                request.mark_prefill_processed()?;

                for &token in &generated[group_index] {
                    if request.is_finished() {
                        break;
                    }

                    request.push_generated_token(
                        token,
                        self.eos_token_id,
                    )?;
                }

                if finished[group_index] && !request.is_finished() {
                    if let Some(eos_id) = self.eos_token_id {
                        request.push_generated_token(
                            eos_id,
                            self.eos_token_id,
                        )?;
                    }
                }

                outputs[request_index] = decode_tokens(
                    &self.tokenizer,
                    &request.generated_tokens,
                )?;
            }
        }

        Ok(outputs)
    }

    /// Create another inference engine using a cloned model.
    pub fn fork(&self) -> Self {
        let mut model = self.model.clone();

        // Clear sequence ID 0 in the cloned model.
        model.clear_kv_cache();

        Self {
            model,
            tokenizer: self.tokenizer.clone(),
            device: self.device.clone(),
            eos_token_id: self.eos_token_id,
        }
    }

    /// Generate a response without streaming.
    pub fn generate(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<String> {
        self.generate_with_callback(
            prompt,
            max_new_tokens,
            |_, _| {},
        )
    }

    /// Generate a response and invoke a callback for every token.
    pub fn generate_with_callback<F>(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        mut on_token: F,
    ) -> Result<String>
    where
        F: FnMut(u32, &str),
    {
        validate_generation_params(max_new_tokens, 0.0, 1.0)?;

        let prompt_tokens = encode_prompt(&self.tokenizer, prompt)?;

        anyhow::ensure!(
            !prompt_tokens.is_empty(),
            "Prompt produced no tokens"
        );

        // Clear any previous cache for this single request.
        self.model.clear_kv_cache();

        // Prefill.
        let input =
            Tensor::new(prompt_tokens.as_slice(), &self.device)?
                .unsqueeze(0)?;

        let logits = self.model.forward(&input, 0, &[0])?;

        let mut next_token = logits
            .squeeze(0)?
            .argmax(0)?
            .to_scalar::<u32>()?;

        let mut generated_tokens: Vec<u32> = Vec::new();

        // Decode.
        for position in 0..max_new_tokens {
            if Some(next_token) == self.eos_token_id {
                break;
            }

            generated_tokens.push(next_token);

            let current_text =
                decode_tokens(&self.tokenizer, &generated_tokens)?;

            on_token(next_token, &current_text);

            if position + 1 == max_new_tokens {
                break;
            }

            let input =
                Tensor::new(&[next_token], &self.device)?
                    .unsqueeze(0)?;

            let logits = self.model.forward(
                &input,
                prompt_tokens.len() + position,
                &[0],
            )?;

            next_token = logits
                .squeeze(0)?
                .argmax(0)?
                .to_scalar::<u32>()?;
        }

        // Release the cache after generation.
        self.model.clear_kv_cache();

        decode_tokens(&self.tokenizer, &generated_tokens)
    }

    /// Generate token IDs for a single prompt.
    pub fn generate_tokens_single(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>> {
        validate_generation_params(max_new_tokens, 0.0, 1.0)?;

        let prompt_tokens = encode_prompt(&self.tokenizer, prompt)?;

        anyhow::ensure!(
            !prompt_tokens.is_empty(),
            "Prompt cannot be empty"
        );

        self.model.clear_kv_cache();

        let input =
            Tensor::new(prompt_tokens.as_slice(), &self.device)?
                .unsqueeze(0)?;

        let logits = self.model.forward(&input, 0, &[0])?;

        let mut next_token = logits
            .squeeze(0)?
            .argmax(0)?
            .to_scalar::<u32>()?;

        let mut generated_tokens: Vec<u32> = Vec::new();

        for position in 0..max_new_tokens {
            if Some(next_token) == self.eos_token_id {
                break;
            }

            generated_tokens.push(next_token);

            if position + 1 == max_new_tokens {
                break;
            }

            let input =
                Tensor::new(&[next_token], &self.device)?
                    .unsqueeze(0)?;

            let logits = self.model.forward(
                &input,
                prompt_tokens.len() + position,
                &[0],
            )?;

            next_token = logits
                .squeeze(0)?
                .argmax(0)?
                .to_scalar::<u32>()?;
        }

        self.model.clear_kv_cache();

        Ok(generated_tokens)
    }

    /// Generate token IDs for multiple prompts.
    pub fn generate_tokens_batch(
        &mut self,

        prompts: &[String],
        max_new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>> {
        validate_generation_params(max_new_tokens, 0.0, 1.0)?;

        anyhow::ensure!(!prompts.is_empty(), "Batch cannot be empty");

        let mut token_rows = Vec::with_capacity(prompts.len());

        for prompt in prompts {
            let tokens = encode_prompt(&self.tokenizer, prompt)?;

            anyhow::ensure!(
                !tokens.is_empty(),
                "Prompt cannot be empty"
            );

            token_rows.push(tokens);
        }

        let token_limits = vec![max_new_tokens; token_rows.len()];

        let seq_ids: Vec<u64> =
            (0..token_rows.len()).map(|i| i as u64).collect();

        let (generated_tokens, _) = self.generate_batch_token_ids(
            &token_rows,
            &token_limits,
            &seq_ids,
        )?;

        Ok(generated_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model_paths() -> (&'static str, &'static str) {
        (
            "models/Qwen2-0.5B-Instruct-GGUF/Qwen2-0.5B-Instruct-Q4_K_M.gguf",
            "models/Qwen2-0.5B-Instruct/tokenizer.json",
        )
    }
    #[test]
    #[ignore = "requires model files on disk"]
    fn batch_matches_single_token_ids() {
        let (model_path, tokenizer_path) = model_paths();

        let engine =
            InferenceEngine::new(model_path, tokenizer_path).unwrap();

        let prompt = "Explain neural networks in simple terms.";
        let max_new_tokens = 10;

        let mut single_engine = engine.fork();

        let single_ids = single_engine
            .generate_tokens_single(prompt, max_new_tokens)
            .unwrap();

        let mut batch_engine = engine.fork();

        let batch_ids = batch_engine
            .generate_tokens_batch(
                &[prompt.to_string(), prompt.to_string()],
                max_new_tokens,
            )
            .unwrap();

        println!("single IDs: {:?}", single_ids);
        println!("batch[0] IDs: {:?}", batch_ids[0]);
        println!("batch[1] IDs: {:?}", batch_ids[1]);

        assert_eq!(
            single_ids,
            batch_ids[0],
            "Row 0 of batch diverged from single-request generation"
        );

        assert_eq!(
            batch_ids[0],
            batch_ids[1],
            "Rows of the batch diverged from each other"
        );
    }

    #[test]
    #[ignore = "requires model files on disk"]
    fn different_prompts_batch_correctness() {
        let (model_path, tokenizer_path) = model_paths();

        let engine =
            InferenceEngine::new(model_path, tokenizer_path).unwrap();

                
        let candidates = [
            "Explain neural networks in simple terms.",
            "Describe how databases store information.",
            "What is cloud computing?",
            "Explain computer networking.",
            "Describe operating systems.",
            "What is machine learning?",
        ];

        let mut matching_prompts = None;

        'outer: for i in 0..candidates.len() {
            let tokens_a =
                encode_prompt(&engine.tokenizer, candidates[i]).unwrap();

            for j in (i + 1)..candidates.len() {
                let tokens_b =
                    encode_prompt(&engine.tokenizer, candidates[j]).unwrap();

                if tokens_a.len() == tokens_b.len() {
                    matching_prompts = Some((
                        candidates[i],
                        candidates[j],
                        tokens_a,
                        tokens_b,
                    ));
                    break 'outer;
                }
            }
        }

        let (prompt_a, prompt_b, tokens_a, tokens_b) =
            matching_prompts.expect("No equal-length prompt pair found");

        println!("Prompt A: {prompt_a}");
        println!("Prompt B: {prompt_b}");
        println!("Both prompt lengths: {}", tokens_a.len());

        let mut single_engine = engine.fork();

        let single_a = single_engine
            .generate_tokens_single(&prompt_a, 10)
            .unwrap();

        let single_b = single_engine
            .generate_tokens_single(&prompt_b, 10)
            .unwrap();

        let mut batch_engine = engine.fork();

        let batch = batch_engine
            .generate_tokens_batch(
                &[prompt_a.to_string(), prompt_b.to_string()],
                10,
            )
            .unwrap();

        assert_eq!(single_a, batch[0]);
        assert_eq!(single_b, batch[1]);

        println!("Different-prompt batch correctness passed!");
    }

    #[test]
    #[ignore = "requires model files on disk"]
    fn stepwise_batch_matches_single_generation() {
        let (model_path, tokenizer_path) = model_paths();

        let engine =
            InferenceEngine::new(model_path, tokenizer_path).unwrap();

        let prompt = "Explain neural networks in simple terms.";
        let max_new_tokens = 10;

        // Generate using the existing single-request implementation.
        let mut single_engine = engine.fork();

        let expected = single_engine
            .generate_tokens_single(prompt, max_new_tokens)
            .unwrap();

        // Generate using the new step-wise implementation.
        let mut batch_engine = engine.fork();

        let prompt_tokens =
            encode_prompt(&batch_engine.tokenizer, prompt).unwrap();

        let mut states = batch_engine
            .prefill_batch(
                &[prompt_tokens],
                &[max_new_tokens],
                &[100],
            )
            .unwrap();

        // Execute one decode step at a time.
        while states.iter().any(|state| !state.finished) {
            batch_engine.decode_batch_step(&mut states).unwrap();
        }

        let actual = &states[0].generated_tokens;

        assert_eq!(
            &expected,
            actual,
            "Step-wise generation differs from single-request generation"
        );

        // Release the test request's KV cache.
        batch_engine.model.clear_request_kv_cache(100);

        println!("Step-wise batch correctness passed!");
    }

    #[test]
    #[ignore = "requires model files on disk"]
    fn stepwise_multiple_requests_match_single_generation() {
        let (model_path, tokenizer_path) = model_paths();

        let engine =
            InferenceEngine::new(model_path, tokenizer_path).unwrap();

        let candidates = [
            "Explain neural networks in simple terms.",
            "Describe how databases store information.",
            "What is cloud computing?",
            "Explain computer networking.",
            "Describe operating systems.",
            "What is machine learning?",
        ];

        let mut matching_prompts = None;

        'outer: for i in 0..candidates.len() {
            let tokens_a =
                encode_prompt(&engine.tokenizer, candidates[i]).unwrap();

            for j in (i + 1)..candidates.len() {
                let tokens_b =
                    encode_prompt(&engine.tokenizer, candidates[j]).unwrap();

                if tokens_a.len() == tokens_b.len() {
                    matching_prompts = Some((
                        candidates[i],
                        candidates[j],
                        tokens_a,
                        tokens_b,
                    ));
                    break 'outer;
                }
            }
        }

        let (prompt_a, prompt_b, tokens_a, tokens_b) =
            matching_prompts.expect("No equal-length prompt pair found");

        println!("Prompt A: {prompt_a}");
        println!("Prompt B: {prompt_b}");

        let mut single_engine = engine.fork();

        let expected_a = single_engine
            .generate_tokens_single(prompt_a, 10)
            .unwrap();

        let expected_b = single_engine
            .generate_tokens_single(prompt_b, 10)
            .unwrap();

        let mut batch_engine = engine.fork();

        let mut states = batch_engine
            .prefill_batch(
                &[tokens_a, tokens_b],
                &[10, 10],
                &[101, 102],
            )
            .unwrap();

        while states.iter().any(|state| !state.finished) {
            batch_engine.decode_batch_step(&mut states).unwrap();
        }
        println!("\nRequest A:");
        println!("Independent: {:?}", expected_a);
        println!("Batched:     {:?}", states[0].generated_tokens);
        println!("\nRequest B:");
        println!("Independent: {:?}", expected_b);
        println!("Batched:     {:?}", states[1].generated_tokens);
        assert_eq!(
            expected_a,
            states[0].generated_tokens,
            "Request A diverged"
        );
        assert_eq!(
            expected_b,
            states[1].generated_tokens,
            "Request B diverged"
        );
        batch_engine.model.clear_request_kv_cache(101);
        batch_engine.model.clear_request_kv_cache(102);
        println!("Multi-request step-wise correctness passed!");
    }

    #[test]
    #[ignore = "requires model files on disk"]
    fn different_prompts_batch_match_independent_inference() {
        let (model_path, tokenizer_path) = model_paths();

        let engine =
            InferenceEngine::new(model_path, tokenizer_path).unwrap();

        // Different candidate prompts.
        let candidates = [
            "Explain neural networks in simple terms.",
            "Describe how databases store information.",
            "What is cloud computing?",
            "Explain the basics of computer networking.",
            "Describe how an operating system works.",
        ];

        // Tokenize candidates and find two different prompts
        // having the same token length.
        let mut matching_prompts = None;

        'outer: for i in 0..candidates.len() {
            let tokens_a =
                encode_prompt(&engine.tokenizer, candidates[i]).unwrap();

            for j in (i + 1)..candidates.len() {
                let tokens_b =
                    encode_prompt(&engine.tokenizer, candidates[j]).unwrap();

                if tokens_a.len() == tokens_b.len() {
                    matching_prompts = Some((
                        candidates[i],
                        candidates[j],
                        tokens_a,
                        tokens_b,
                    ));
                    break 'outer;
                }
            }
        }

        let (prompt_a, prompt_b, tokens_a, tokens_b) =
            matching_prompts.expect("No equal-length prompt pair found");

        assert_ne!(prompt_a, prompt_b);

        println!("Prompt A: {prompt_a}");
        println!("Prompt B: {prompt_b}");
        println!("Prompt token length: {}", tokens_a.len());

        // Run each prompt independently using separate engines.
        let mut engine_a = engine.fork();
        let mut engine_b = engine.fork();

        let expected_a = engine_a
            .generate_tokens_single(prompt_a, 10)
            .unwrap();

        let expected_b = engine_b
            .generate_tokens_single(prompt_b, 10)
            .unwrap();

        // Now process both prompts together.
        let mut batch_engine = engine.fork();

        let mut states = batch_engine
            .prefill_batch(
                &[tokens_a, tokens_b],
                &[10, 10],
                &[101, 102],
            )
            .unwrap();

        // Continue decoding until both requests finish.
        while states.iter().any(|state| !state.finished) {
            batch_engine.decode_batch_step(&mut states).unwrap();
        }

        let actual_a = &states[0].generated_tokens;
        let actual_b = &states[1].generated_tokens;

        println!("Independent A: {expected_a:?}");
        println!("Batched A:     {actual_a:?}");

        println!("Independent B: {expected_b:?}");
        println!("Batched B:     {actual_b:?}");

        assert_eq!(&expected_a, actual_a);
        assert_eq!(&expected_b, actual_b);

        // Clean up the two independent KV caches.
        batch_engine.model.clear_request_kv_cache(101);
        batch_engine.model.clear_request_kv_cache(102);

        println!("Different-prompt batch correctness passed!");
    }

}
