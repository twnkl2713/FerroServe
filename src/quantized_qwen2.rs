// src/quantized_qwen2.rs

//! Quantized Qwen2 model integration.
//!
//! Uses Candle's built-in GGUF implementation.
//! KV-cache management is handled internally by Candle.

pub use candle_transformers::models::quantized_qwen2::ModelWeights;
