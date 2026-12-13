mod api;
mod inference;

use std::fs;
use std::sync::Arc;

use anyhow::Result;
use axum::routing::{get, post};
use axum::Router;
use candle_core::Device;
use candle_transformers::models::qwen2::Config;
use tokenizers::Tokenizer;

use crate::api::AppState;
use crate::inference::ModelHandle;

// simple endpoint to check whether the server is running
async fn health() -> &'static str {
    "ok"
}

#[tokio::main]
async fn main() -> Result<()> {
    // initialize tracing for server logs
    tracing_subscriber::fmt::init();

    let model_dir = "models/Qwen2-0.5B-Instruct";
    let device = Device::Cpu;

    // load the model configuration
    let config_str = fs::read_to_string(format!("{}/config.json", model_dir))?;
    let mut config: Config = serde_json::from_str(&config_str)?;

    // disable sliding window attention for now
    config.use_sliding_window = false;

    // build a model handle instead of loading the model once
    // inference.rs rebuilds the model per step to avoid the candle 0.8.4 mask bug
    let model = ModelHandle::new(
        config,
        format!("{}/model.safetensors", model_dir),
        device,
    );

    // load the tokenizer used to convert input text into token IDs
    let tokenizer = Tokenizer::from_file(format!("{}/tokenizer.json", model_dir))
        .map_err(anyhow::Error::msg)?;

    // share the model and tokenizer with the request handlers
    // the mutex ensures only one request can access the model at a time
    // Arc allows the state to be shared across the axum application
    let state = AppState {
        model: Arc::new(tokio::sync::Mutex::new(model)),
        tokenizer: Arc::new(tokenizer),
    };

    // register the available routes and attach the shared application state
    let app = Router::new()
        .route("/health", get(health))
        .route("/generate", post(api::generate))
        .route("/generate/stream", post(api::generate_stream))
        .with_state(state);

    // bind the server to localhost on port 3000
    let listener = tokio::net::TcpListener::bind("127.0.0.1:3000").await?;

    // log the address once the server starts listening
    tracing::info!("listening on {}", listener.local_addr()?);

    // start serving incoming HTTP requests
    axum::serve(listener, app).await?;

    Ok(())
}