use anyhow::{Context, Result};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_qwen2::ModelWeights;
use std::fs::File;
use std::path::Path;
use tokenizers::Tokenizer;

use crate::utils::{decode_tokens, encode_prompt, validate_generation_params};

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
        let mut file = File::open(model_path.as_ref()).context("Failed to open GGUF model")?;

        let content =
            gguf_file::Content::read(&mut file).context("Failed to read GGUF model metadata")?;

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
    /// Generate responses for multiple equal-length prompts in one model batch.
    ///
    /// This initial implementation uses greedy decoding and a shared
    /// max_new_tokens limit for every request.
    pub fn generate_batch(
        &mut self,
        prompts: &[String],
        max_new_tokens: usize,
    ) -> Result<Vec<String>> {
        validate_generation_params(max_new_tokens, 0.0, 1.0)?;

        anyhow::ensure!(!prompts.is_empty(), "Batch cannot be empty");

        // Tokenize every prompt.
        let mut token_rows = Vec::with_capacity(prompts.len());

        for prompt in prompts {
            let tokens = encode_prompt(&self.tokenizer, prompt)?;
            anyhow::ensure!(!tokens.is_empty(), "Prompt produced no tokens");
            token_rows.push(tokens);
        }

        // This prototype requires equal-length prompts.
        let prompt_len = token_rows[0].len();

        anyhow::ensure!(
            token_rows.iter().all(|tokens| tokens.len() == prompt_len),
            "All prompts in a batch must have the same token length"
        );

        let batch_size = token_rows.len();

        // Flatten token rows into a [batch_size, prompt_len] tensor.
        let flat_tokens: Vec<u32> = token_rows
            .iter()
            .flat_map(|tokens| tokens.iter().copied())
            .collect();

        let input = Tensor::from_vec(flat_tokens, (batch_size, prompt_len), &self.device)?;

        // Start with a clean KV cache for this batch.
        self.model.clear_kv_cache();

        // Prefill all prompts together.
        let logits = self.model.forward(&input, 0)?;

        // Obtain the next token independently for each batch row.
        let mut next_tokens = logits.argmax(1)?.to_vec1::<u32>()?;

        let mut generated_tokens: Vec<Vec<u32>> = vec![Vec::new(); batch_size];

        let mut finished = vec![false; batch_size];

        for position in 0..max_new_tokens {
            // Record the next token for each unfinished request.
            for row in 0..batch_size {
                if finished[row] {
                    continue;
                }

                let token = next_tokens[row];

                if Some(token) == self.eos_token_id {
                    finished[row] = true;
                    continue;
                }

                generated_tokens[row].push(token);

                if generated_tokens[row].len() >= max_new_tokens {
                    finished[row] = true;
                }
            }

            // Stop when every request has finished.
            if finished.iter().all(|&done| done) {
                break;
            }

            // No further forward pass is needed after the final generation step.
            if position + 1 == max_new_tokens {
                break;
            }

            // Keep the batch shape constant. Finished rows receive an EOS
            // placeholder (or token 0 if the tokenizer has no EOS token).
            let placeholder = self.eos_token_id.unwrap_or(0);

            let decode_tokens: Vec<u32> = (0..batch_size)
                .map(|row| {
                    if finished[row] {
                        placeholder
                    } else {
                        next_tokens[row]
                    }
                })
                .collect();

            let decode_input = Tensor::from_vec(decode_tokens, (batch_size, 1), &self.device)?;

            // Decode one token position for every row.
            let logits = self.model.forward(&decode_input, prompt_len + position)?;

            next_tokens = logits.argmax(1)?.to_vec1::<u32>()?;
        }

        // Decode each request's generated token sequence.
        generated_tokens
            .iter()
            .map(|tokens| decode_tokens(&self.tokenizer, tokens))
            .collect()
    }
    /// Create an independent inference instance sharing model weights.
    ///
    /// Each fork gets its own KV-cache state.
    pub fn fork(&self) -> Self {
        let mut model = self.model.clone();

        // Never inherit another request's KV cache.
        model.clear_kv_cache();

        Self {
            model,
            tokenizer: self.tokenizer.clone(),
            device: self.device.clone(),
            eos_token_id: self.eos_token_id,
        }
    }

    /// Generate text using greedy decoding.
    ///
    /// Processes the prompt once (prefill), then feeds
    /// one generated token per forward pass (decode).
    pub fn generate(&mut self, prompt: &str, max_new_tokens: usize) -> Result<String> {
        self.generate_with_callback(prompt, max_new_tokens, |_, _| {})
    }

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

        anyhow::ensure!(!prompt_tokens.is_empty(), "Prompt produced no tokens");

        // Reset cache for this independent request.
        self.model.clear_kv_cache();

        // Process the prompt once.
        let input = Tensor::new(prompt_tokens.as_slice(), &self.device)?.unsqueeze(0)?;

        let logits = self.model.forward(&input, 0)?;

        let mut next_token = logits.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?;

        let mut generated_tokens: Vec<u32> = Vec::new();

        for position in 0..max_new_tokens {
            if Some(next_token) == self.eos_token_id {
                break;
            }

            generated_tokens.push(next_token);

            // Decode the accumulated tokens so partial UTF-8
            // sequences are handled safely.
            let current_text = decode_tokens(&self.tokenizer, &generated_tokens)?;

            // Notify the streaming client.
            on_token(next_token, &current_text);

            if position + 1 == max_new_tokens {
                break;
            }

            // Process only the newly generated token.
            let input = Tensor::new(&[next_token], &self.device)?.unsqueeze(0)?;

            let logits = self.model.forward(&input, prompt_tokens.len() + position)?;

            next_token = logits.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?;
        }
        decode_tokens(&self.tokenizer, &generated_tokens)
    }
}
