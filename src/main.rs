mod api;
mod batch;
mod inference;
mod quantized_qwen2;
mod scheduler;
mod utils;

use anyhow::Result;
use inference::InferenceEngine;
use std::net::SocketAddr;
use scheduler::Scheduler;

#[tokio::main]
async fn main() -> Result<()> {
    println!("Starting FerroServe...");

    let model_path =
        "models/Qwen2-0.5B-Instruct-GGUF/Qwen2-0.5B-Instruct-Q4_K_M.gguf";

    let tokenizer_path =
        "models/Qwen2-0.5B-Instruct/tokenizer.json";

    println!("Loading Qwen2 model...");

    let engine = InferenceEngine::new(model_path, tokenizer_path)?;

    // Initialize the scheduler.
    let scheduler = Scheduler::new(4)?;

    println!("Scheduler initialized with batch size 4.");

    let app = api::create_router(engine, scheduler);

    let address = SocketAddr::from(([127, 0, 0, 1], 3000));

    let listener = tokio::net::TcpListener::bind(address).await?;

    println!("FerroServe listening on http://{}", address);

    axum::serve(listener, app).await?;

    Ok(())
}
