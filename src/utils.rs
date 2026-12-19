use anyhow::{ensure, Result};
use tokenizers::Tokenizer;

/// Convert prompt text into token IDs.
pub fn encode_prompt(tokenizer: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
    let encoding = tokenizer.encode(prompt, true).map_err(anyhow::Error::msg)?;

    Ok(encoding.get_ids().to_vec())
}

/// Convert token IDs into text.
pub fn decode_tokens(tokenizer: &Tokenizer, tokens: &[u32]) -> Result<String> {
    tokenizer.decode(tokens, true).map_err(anyhow::Error::msg)
}

/// Retrieve a special token ID.
pub fn get_token_id(tokenizer: &Tokenizer, token: &str) -> Option<u32> {
    tokenizer.token_to_id(token)
}

/// Validate generation parameters.
pub fn validate_generation_params(
    max_new_tokens: usize,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    ensure!(
        max_new_tokens > 0,
        "max_new_tokens must be greater than zero"
    );

    ensure!(
        temperature.is_finite() && temperature >= 0.0,
        "Temperature must be finite and non-negative"
    );

    ensure!(
        top_p.is_finite() && top_p > 0.0 && top_p <= 1.0,
        "top_p must be between 0 and 1"
    );

    Ok(())
}
