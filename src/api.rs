use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use async_stream::stream;
use axum::{
    extract::State,
    http::StatusCode,
    response::sse::{Event, KeepAlive, Sse},
    routing::post,
    Json, Router,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::inference::InferenceEngine;

pub type AppState = Arc<Mutex<InferenceEngine>>;

#[derive(Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_new_tokens: Option<usize>,
}

#[derive(Serialize)]
pub struct GenerateResponse {
    pub text: String,
}

enum StreamMessage {
    Token(String),
    Done(String),
    Error(String),
}

pub fn create_router(engine: InferenceEngine) -> Router {
    let state = Arc::new(Mutex::new(engine));

    Router::new()
        .route("/generate", post(generate_handler))
        .route("/generate/stream", post(stream_handler))
        .with_state(state)
}

// Non-streaming generation with an independent model instance.
async fn generate_handler(
    State(state): State<AppState>,
    Json(request): Json<GenerateRequest>,
) -> Result<Json<GenerateResponse>, (StatusCode, String)> {
    let prompt = request.prompt;
    let max_tokens = request.max_new_tokens.unwrap_or(128);

    let result = tokio::task::spawn_blocking(move || {
        // Lock only long enough to create an independent model fork.
        let mut engine = {
            let master = state
                .lock()
                .map_err(|_| "Inference engine lock poisoned".to_string())?;

            master.fork()
        };

        engine
            .generate(&prompt, max_tokens)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(GenerateResponse { text: result }))
}

// Incremental SSE generation with an independent model instance.
async fn stream_handler(
    State(state): State<AppState>,
    Json(request): Json<GenerateRequest>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let (tx, mut rx) = mpsc::unbounded_channel::<StreamMessage>();

    let prompt = request.prompt;
    let max_tokens = request.max_new_tokens.unwrap_or(128);

    tokio::task::spawn_blocking(move || {
        let mut engine = match state.lock() {
            Ok(master) => master.fork(),
            Err(_) => {
                let _ = tx.send(StreamMessage::Error(
                    "Inference engine lock poisoned".to_string(),
                ));
                return;
            }
        };

        let result = engine.generate_with_callback(&prompt, max_tokens, |token_id, text| {
            let payload = serde_json::json!({
                "token_id": token_id,
                "text": text
            });

            let _ = tx.send(StreamMessage::Token(payload.to_string()));
        });

        match result {
            Ok(text) => {
                let _ = tx.send(StreamMessage::Done(
                    serde_json::json!({"text": text}).to_string(),
                ));
            }
            Err(error) => {
                let _ = tx.send(StreamMessage::Error(error.to_string()));
            }
        }
    });

    let event_stream = stream! {
        while let Some(message) = rx.recv().await {
            let event = match message {
                StreamMessage::Token(data) => {
                    Event::default().event("token").data(data)
                }
                StreamMessage::Done(data) => {
                    Event::default().event("done").data(data)
                }
                StreamMessage::Error(error) => {
                    Event::default()
                        .event("error")
                        .data(serde_json::json!({"error": error}).to_string())
                }
            };

            yield Ok::<Event, Infallible>(event);
        }
    };

    Sse::new(event_stream).keep_alive(KeepAlive::default())
}
