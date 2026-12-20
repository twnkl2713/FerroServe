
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
            "Explain cloud computing in simple terms.",
            "Describe how operating systems work.",
            "Explain the concept of machine learning.",
            "Describe how computer networks communicate.",
        ];

        // Find two different prompts with equal token lengths.
        let mut seen: BTreeMap<usize, (String, Vec<u32>)> = BTreeMap::new();

        let mut selected = None;

        for prompt in candidates {
            let tokens = encode_prompt(&engine.tokenizer, prompt).unwrap();

            if let Some((first_prompt, first_tokens)) = seen.get(&tokens.len()) {
                selected = Some((
                    first_prompt.clone(),
                    first_tokens.clone(),
                    prompt.to_string(),
                    tokens,
                ));
                break;
            }

            seen.insert(
                tokens.len(),
                (prompt.to_string(), tokens),
            );
        }

        let (prompt_a, _, prompt_b, _) =
            selected.expect("Could not find two equal-length prompts");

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
                &[prompt_a, prompt_b],
                10,
            )
            .unwrap();

        assert_eq!(single_a, batch[0]);
        assert_eq!(single_b, batch[1]);

        println!("Different-prompt batch correctness passed!");
    }
}
