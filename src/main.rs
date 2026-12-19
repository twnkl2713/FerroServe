mod api;
mod batch;
mod inference;
mod quantized_qwen2;
mod scheduler;
mod utils;

use anyhow::Result;
use inference::InferenceEngine;
use std::net::SocketAddr;

#[tokio::main]
async fn main() -> Result<()> {
    println!("Starting FerroServe...");

    let model_path = "models/Qwen2-0.5B-Instruct-GGUF/Qwen2-0.5B-Instruct-Q4_K_M.gguf";

    let tokenizer_path = "models/Qwen2-0.5B-Instruct/tokenizer.json";

    println!("Loading Qwen2 model...");

    let engine = InferenceEngine::new(model_path, tokenizer_path)?;

    let mut test_engine = engine.fork();

    let prompts = vec![
        "Explain neural networks in simple terms.".to_string(),
        "Explain neural networks in simple terms.".to_string(),
    ];

    let outputs = test_engine.generate_batch(&prompts, 50)?;

    for (index, output) in outputs.iter().enumerate() {
        println!("Request {}: {}", index + 1, output);
    }

    let mut test_engine = engine.fork();

    let prompts = vec![
        "Explain neural networks in simple terms.".to_string(),
        "Explain neural networks in simple terms.".to_string(),
    ];

    // 1. Batched inference test
    let outputs = test_engine.generate_batch(&prompts, 50)?;

    for (index, output) in outputs.iter().enumerate() {
        println!("Batched {}: {}", index + 1, output);
    }

    // 2. Sequential inference comparison
    let mut sequential_engine = engine.fork();

    for (index, prompt) in prompts.iter().enumerate() {
        let output = sequential_engine.generate(prompt, 50)?;

        println!("Sequential {}: {}", index + 1, output);
    }
    
    println!("Model loaded successfully!");

    let app = api::create_router(engine);

    let address = SocketAddr::from(([127, 0, 0, 1], 3000));

    let listener = tokio::net::TcpListener::bind(address).await?;

    println!("FerroServe listening on http://{}", address);

    axum::serve(listener, app).await?;

    Ok(())
}
