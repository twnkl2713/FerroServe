use std::collections::HashMap;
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
use crate::scheduler::Scheduler;
use crate::batch::BatchRequest;
use crate::scheduler::GenerationRequest;

#[derive(Clone)]
pub struct AppState {
    request_tx: mpsc::UnboundedSender<InferenceJob>,
}

struct InferenceJob {
    prompt: String,
    max_new_tokens: usize,
    is_streaming: bool,
    response_tx: mpsc::UnboundedSender<StreamMessage>,
}

enum StreamMessage {
    Token(String),
    Done(String),
    Error(String),
}

#[derive(Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_new_tokens: Option<usize>,
}

#[derive(Serialize, Deserialize)]
pub struct GenerateResponse {
    pub text: String,
}

pub fn create_router(engine: InferenceEngine, scheduler: Scheduler) -> Router {
    let (request_tx, request_rx) = mpsc::unbounded_channel();

    let shared_engine = Arc::new(Mutex::new(engine));

    tokio::spawn(run_inference_worker(
        request_rx,
        shared_engine,
        scheduler,
    ));

    let state = AppState { request_tx };

    Router::new()
        .route("/generate", post(generate_handler))
        .route("/generate/stream", post(stream_handler))
        .with_state(state)
}

async fn run_inference_worker(
    mut request_rx: mpsc::UnboundedReceiver<InferenceJob>,
    engine: Arc<Mutex<InferenceEngine>>,
    mut scheduler: Scheduler,
) {
    let mut response_channels = HashMap::new();
    let mut streaming_jobs = HashMap::new();

    while let Some(job) = request_rx.recv().await {
        let is_streaming = job.is_streaming;

        match scheduler.enqueue(job.prompt, job.max_new_tokens) {
            Ok(id) => {
                response_channels.insert(id, job.response_tx);

                if is_streaming {
                    streaming_jobs.insert(id, true);
                }
            }
            Err(error) => {
                let _ = job.response_tx.send(StreamMessage::Error(error.to_string()));
                continue;
            }
        }

        // Collect additional requests already waiting in the channel.
        while let Ok(job) = request_rx.try_recv() {
            let is_streaming = job.is_streaming;

            match scheduler.enqueue(job.prompt, job.max_new_tokens) {
                Ok(id) => {
                    response_channels.insert(id, job.response_tx);

                    if is_streaming {
                        streaming_jobs.insert(id, true);
                    }
                }
                Err(error) => {
                    let _ = job.response_tx.send(StreamMessage::Error(error.to_string()));
                }
            }
        }

        loop {
            let admitted = scheduler.admit_waiting();

            if admitted.is_empty() {
                break;
            }

            // Separate streaming and batch requests.
            let mut batch_requests = Vec::new();
            let mut batch_ids = Vec::new();

            for request in admitted {
                if streaming_jobs.remove(&request.id).is_some() {
                    // Preserve the existing streaming execution path.
                    let Some(response_tx) = response_channels.remove(&request.id) else {
                        scheduler.fail(request.id);
                        continue;
                    };

                    let engine = Arc::clone(&engine);
                    let prompt = request.prompt.clone();
                    let max_new_tokens = request.max_new_tokens;
                    let error_tx = response_tx.clone();

                    let result = tokio::task::spawn_blocking(move || {
                        let mut request_engine = {
                            let master = engine
                                .lock()
                                .map_err(|_| "Inference engine lock poisoned".to_string())?;

                            master.fork()
                        };

                        request_engine
                            .generate_with_callback(
                                &prompt,
                                max_new_tokens,
                                |token_id, text| {
                                    let payload = serde_json::json!({
                                        "token_id": token_id,
                                        "text": text
                                    });

                                    let _ = response_tx.send(
                                        StreamMessage::Token(payload.to_string())
                                    );
                                },
                            )
                            .map_err(|error| error.to_string())
                    }).await;

                    match result {
                        Ok(Ok(generated)) => {
                            let _ = error_tx.send(StreamMessage::Done(
                                serde_json::json!({"text": generated}).to_string()
                            ));
                            scheduler.complete(request.id);
                        }
                        Ok(Err(error)) => {
                            let _ = error_tx.send(StreamMessage::Error(error));
                            scheduler.fail(request.id);
                        }
                        Err(error) => {
                            let _ = error_tx.send(StreamMessage::Error(
                                format!("Inference task failed: {}", error)
                            ));
                            scheduler.fail(request.id);
                        }
                    }
                } else {
                    batch_ids.push(request.id);
                    batch_requests.push(request);
                }
            }

            if batch_requests.is_empty() {
                continue;
            }

            println!(
                "[BATCH] Executing {} requests together",
                batch_requests.len()
            );

            let engine = Arc::clone(&engine);

            let batch_result = tokio::task::spawn_blocking(move || {
                let mut request_engine = {
                    let master = engine
                        .lock()
                        .map_err(|_| "Inference engine lock poisoned".to_string())?;

                    master.fork()
                };

                let mut prepared = request_engine
                    .prepare_batch_requests(&batch_requests)
                    .map_err(|error| error.to_string())?;

                // Start measuring inference time.
                let started = std::time::Instant::now();

                let outputs = request_engine
                    .generate_batch_requests(&mut prepared)
                    .map_err(|error| error.to_string())?;

                // Calculate benchmark metrics.
                let elapsed_secs = started.elapsed().as_secs_f64();

                let total_tokens: usize = prepared
                    .iter()
                    .map(|request| request.generated_token_count())
                    .sum();

                let tokens_per_second = if elapsed_secs > 0.0 {
                    total_tokens as f64 / elapsed_secs
                } else {
                    0.0
                };

                println!(
                    "[BENCH] batch_size={} generated_tokens={} elapsed={:.2}s throughput={:.2} tokens/s",
                    prepared.len(),
                    total_tokens,
                    elapsed_secs,
                    tokens_per_second
                );

                Ok::<_, String>((outputs, prepared))
            }).await;

            match batch_result {
                Ok(Ok((outputs, prepared))) => {
                    for ((id, output), _request) in batch_ids
                        .into_iter()
                        .zip(outputs.into_iter())
                        .zip(prepared.into_iter())
                    {
                        if let Some(response_tx) = response_channels.remove(&id) {
                            let _ = response_tx.send(StreamMessage::Done(
                                serde_json::json!({"text": output}).to_string()
                            ));
                        }

                        scheduler.complete(id);
                    }
                }
                Ok(Err(error)) => {
                    for id in batch_ids {
                        if let Some(response_tx) = response_channels.remove(&id) {
                            let _ = response_tx.send(
                                StreamMessage::Error(error.clone())
                            );
                        }

                        scheduler.fail(id);
                    }
                }
                Err(error) => {
                    for id in batch_ids {
                        if let Some(response_tx) = response_channels.remove(&id) {
                            let _ = response_tx.send(StreamMessage::Error(
                                format!("Batch inference task failed: {}", error)
                            ));
                        }

                        scheduler.fail(id);
                    }
                }
            }
        }
    }
}

async fn generate_handler(
    State(state): State<AppState>,
    Json(request): Json<GenerateRequest>,
) -> Result<Json<GenerateResponse>, (StatusCode, String)> {
    let (response_tx, mut response_rx) = mpsc::unbounded_channel();

    state
        .request_tx
        .send(InferenceJob {
            prompt: request.prompt,
            max_new_tokens: request.max_new_tokens.unwrap_or(128),
            is_streaming: false,
            response_tx,
        })
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;

    while let Some(message) = response_rx.recv().await {
        match message {
            StreamMessage::Token(_) => {}
            StreamMessage::Done(data) => {
                let response: GenerateResponse = serde_json::from_str(&data)
                    .map_err(|error| {
                        (StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
                    })?;

                return Ok(Json(response));
            }
            StreamMessage::Error(error) => {
                return Err((StatusCode::INTERNAL_SERVER_ERROR, error));
            }
        }
    }

    Err((
        StatusCode::INTERNAL_SERVER_ERROR,
        "Inference worker stopped unexpectedly".to_string(),
    ))
}

async fn stream_handler(
    State(state): State<AppState>,
    Json(request): Json<GenerateRequest>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let (response_tx, mut response_rx) = mpsc::unbounded_channel();

    let send_result = state.request_tx.send(InferenceJob {
        prompt: request.prompt,
        max_new_tokens: request.max_new_tokens.unwrap_or(128),
        is_streaming: true,
        response_tx,
    });

    let event_stream = stream! {
        if let Err(error) = send_result {
            yield Ok(Event::default()
                .event("error")
                .data(serde_json::json!({"error": error.to_string()}).to_string()));
            return;
        }

        while let Some(message) = response_rx.recv().await {
            let finished = matches!(
                &message,
                StreamMessage::Done(_) | StreamMessage::Error(_)
            );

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

            yield Ok(event);

            if finished {
                break;
            }
        }
    };

    Sse::new(event_stream).keep_alive(KeepAlive::default())
}
