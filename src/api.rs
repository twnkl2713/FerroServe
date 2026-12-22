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

use crate::inference::{GenerationState, InferenceEngine};
use crate::scheduler::Scheduler;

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

    // Holds a request received while the worker was idle.
    let mut pending_job: Option<InferenceJob> = None;

    loop {
        // 1. Collect requests received since the previous iteration.
        let mut new_jobs = Vec::new();

        if let Some(job) = pending_job.take() {
            new_jobs.push(job);
        }

        while let Ok(job) = request_rx.try_recv() {
            new_jobs.push(job);
        }

        // 2. Collect requests during a short batching window.
        if !new_jobs.is_empty() {
            let deadline = tokio::time::Instant::now()
                + std::time::Duration::from_millis(250);

            while tokio::time::Instant::now() < deadline {
                tokio::select! {
                    Some(job) = request_rx.recv() => {
                        new_jobs.push(job);
                    }

                    _ = tokio::time::sleep_until(deadline) => {
                        break;
                    }
                }
            }
        }

        let collected_jobs_count = new_jobs.len();
        // 3. Enqueue all collected requests.
        for job in new_jobs {
            let is_streaming = job.is_streaming;

            match scheduler.enqueue(job.prompt, job.max_new_tokens) {
                Ok(id) => {
                    response_channels.insert(id, job.response_tx);

                    if is_streaming {
                        streaming_jobs.insert(id, true);
                    }
                }
                Err(error) => {
                    let _ = job.response_tx.send(
                        StreamMessage::Error(error.to_string())
                    );
                }
            }
        }

        println!(
            "[DEBUG] Jobs collected in this cycle: {}",
            collected_jobs_count
        );

        // 3. Admit new requests into available scheduler slots.
        let admitted = scheduler.admit_waiting();

        if !admitted.is_empty() {
            let admitted_ids: Vec<u64> =
                admitted.iter().map(|request| request.id).collect();

            println!(
                "[SCHEDULER] Admitted {} new requests",
                admitted.len()
            );

            let engine_clone = Arc::clone(&engine);

            // Tokenize requests and prefill requests with equal prompt lengths
            // together. Keep their KV caches in the persistent engine.
            let prefill_result = tokio::task::spawn_blocking(move || {
                let mut engine = engine_clone
                    .lock()
                    .map_err(|_| "Inference engine lock poisoned".to_string())?;

                let mut groups: std::collections::BTreeMap<
                    usize,
                    Vec<(u64, usize, Vec<u32>)>,
                > = std::collections::BTreeMap::new();

                for request in admitted {
                    let tokens = engine
                        .encode_prompt_tokens(&request.prompt)
                        .map_err(|error| error.to_string())?;

                    if tokens.is_empty() {
                        return Err(format!(
                            "Request {} produced no prompt tokens",
                            request.id
                        ));
                    }

                    groups
                        .entry(tokens.len())
                        .or_default()
                        .push((
                            request.id,
                            request.max_new_tokens,
                            tokens,
                        ));
                }

                let mut states = Vec::new();

                for group in groups.into_values() {
                    let seq_ids: Vec<u64> =
                        group.iter().map(|item| item.0).collect();

                    let token_limits: Vec<usize> =
                        group.iter().map(|item| item.1).collect();

                    let token_rows: Vec<Vec<u32>> =
                        group.into_iter().map(|item| item.2).collect();

                    let mut group_states = engine
                        .prefill_batch(
                            &token_rows,
                            &token_limits,
                            &seq_ids,
                        )
                        .map_err(|error| error.to_string())?;

                    states.append(&mut group_states);
                }

                Ok::<_, String>(states)
            })
            .await;

            match prefill_result {
                Ok(Ok(states)) => {
                    for state in states {
                        let id = state.seq_id;

                        if let Err(error) = scheduler.add_active_state(state) {
                            if let Ok(mut engine) = engine.lock() {
                                engine.clear_request_cache(id);
                            }

                            if let Some(tx) = response_channels.remove(&id) {
                                let _ = tx.send(StreamMessage::Error(
                                    error.to_string()
                                ));
                            }

                            streaming_jobs.remove(&id);
                            scheduler.fail(id);
                        }
                    }
                }

                Ok(Err(error)) => {
                    if let Ok(mut engine) = engine.lock() {
                        for id in &admitted_ids {
                            engine.clear_request_cache(*id);
                        }
                    }

                    for id in admitted_ids {
                        if let Some(tx) = response_channels.remove(&id) {
                            let _ = tx.send(
                                StreamMessage::Error(error.clone())
                            );
                        }

                        streaming_jobs.remove(&id);
                        scheduler.fail(id);
                    }
                }

                Err(error) => {
                    let message = format!(
                        "Prefill task failed: {}",
                        error
                    );

                    if let Ok(mut engine) = engine.lock() {
                        for id in &admitted_ids {
                            engine.clear_request_cache(*id);
                        }
                    }

                    for id in admitted_ids {
                        if let Some(tx) = response_channels.remove(&id) {
                            let _ = tx.send(
                                StreamMessage::Error(message.clone())
                            );
                        }

                        streaming_jobs.remove(&id);
                        scheduler.fail(id);
                    }
                }
            }
        }

        // 4. Take a snapshot of all active inference states.
        let active_states: Vec<GenerationState> = scheduler
            .active_states()
            .values()
            .cloned()
            .collect();

        // If there is no active work, wait for the next request.
        if active_states.is_empty() {
            match request_rx.recv().await {
                Some(job) => {
                    pending_job = Some(job);
                    continue;
                }
                None => break,
            }
        }

        // 5. Group active requests by their next decode position.
        //
        // Candle's current model forward method uses one shared
        // index_pos for every request in a batch.
        let mut decode_groups: std::collections::BTreeMap<
            usize,
            Vec<GenerationState>,
        > = std::collections::BTreeMap::new();

        for state in active_states {
            let position =
                state.prompt_tokens.len() + state.generated_tokens.len();

            decode_groups
                .entry(position)
                .or_default()
                .push(state);
        }

        // 6. Execute one decode step for each compatible group.
        for (_, mut group_states) in decode_groups {
            let group_ids: Vec<u64> =
                group_states.iter().map(|state| state.seq_id).collect();

            println!(
                "[BATCH] Decoding {} requests at position {}",
                group_states.len(),
                group_states[0].prompt_tokens.len()
                    + group_states[0].generated_tokens.len()
            );

            let engine_clone = Arc::clone(&engine);

            let decode_result = tokio::task::spawn_blocking(move || {
                let mut engine = engine_clone
                    .lock()
                    .map_err(|_| "Inference engine lock poisoned".to_string())?;

                engine
                    .decode_batch_step(&mut group_states)
                    .map_err(|error| error.to_string())?;

                Ok::<_, String>(group_states)
            })
            .await;

            let updated_states = match decode_result {
                Ok(Ok(states)) => states,

                Ok(Err(error)) => {
                    for id in group_ids {
                        if let Some(tx) = response_channels.remove(&id) {
                            let _ = tx.send(
                                StreamMessage::Error(error.clone())
                            );
                        }

                        streaming_jobs.remove(&id);
                        scheduler.fail(id);

                        if let Ok(mut engine) = engine.lock() {
                            engine.clear_request_cache(id);
                        }
                    }

                    continue;
                }

                Err(error) => {
                    let message = format!(
                        "Decode task failed: {}",
                        error
                    );

                    for id in group_ids {
                        if let Some(tx) = response_channels.remove(&id) {
                            let _ = tx.send(
                                StreamMessage::Error(message.clone())
                            );
                        }

                        streaming_jobs.remove(&id);
                        scheduler.fail(id);

                        if let Ok(mut engine) = engine.lock() {
                            engine.clear_request_cache(id);
                        }
                    }

                    continue;
                }
            };

            // 7. Save each updated state and deliver generated output.
            for state in updated_states {
                let id = state.seq_id;

                let previous_token_count = scheduler
                    .get_active_state(id)
                    .map(|active| active.generated_tokens.len())
                    .unwrap_or(0);

                if let Some(active_state) = scheduler.get_active_state_mut(id) {
                    *active_state = state.clone();
                } else {
                    continue;
                }

                let has_new_token =
                    state.generated_tokens.len() > previous_token_count;

                // Send partial output only to streaming requests.
                if has_new_token && streaming_jobs.contains_key(&id) {
                    let text_result = {
                        match engine.lock() {
                            Ok(engine) => {
                                engine.decode_token_ids(
                                    &state.generated_tokens
                                )
                            }
                            Err(_) => {
                                Err(anyhow::anyhow!(
                                    "Inference engine lock poisoned"
                                ))
                            }
                        }
                    };

                    match text_result {
                        Ok(text) => {
                            if let Some(tx) = response_channels.get(&id) {
                                let payload = serde_json::json!({
                                    "token_id": state.generated_tokens.last(),
                                    "text": text
                                });

                                let _ = tx.send(
                                    StreamMessage::Token(
                                        payload.to_string()
                                    )
                                );
                            }
                        }

                        Err(error) => {
                            if let Some(tx) = response_channels.remove(&id) {
                                let _ = tx.send(
                                    StreamMessage::Error(error.to_string())
                                );
                            }

                            streaming_jobs.remove(&id);
                            scheduler.fail(id);

                            if let Ok(mut engine) = engine.lock() {
                                engine.clear_request_cache(id);
                            }

                            continue;
                        }
                    }
                }

                // 8. Complete requests that reached EOS or their token limit.
                if state.finished {
                    let final_text = {
                        match engine.lock() {
                            Ok(engine) => {
                                engine.decode_token_ids(
                                    &state.generated_tokens
                                )
                            }
                            Err(_) => {
                                Err(anyhow::anyhow!(
                                    "Inference engine lock poisoned"
                                ))
                            }
                        }
                    };

                    match final_text {
                        Ok(text) => {
                            if let Some(tx) = response_channels.remove(&id) {
                                let _ = tx.send(
                                    StreamMessage::Done(
                                        serde_json::json!({
                                            "text": text
                                        })
                                        .to_string()
                                    )
                                );
                            }

                            println!(
                                "[SCHEDULER] Request {} completed ({} tokens)",
                                id,
                                state.generated_tokens.len()
                            );

                            scheduler.complete(id);
                        }

                        Err(error) => {
                            if let Some(tx) = response_channels.remove(&id) {
                                let _ = tx.send(
                                    StreamMessage::Error(error.to_string())
                                );
                            }

                            scheduler.fail(id);
                        }
                    }

                    streaming_jobs.remove(&id);

                    // Release this request's KV cache without disturbing
                    // the caches belonging to other active requests.
                    if let Ok(mut engine) = engine.lock() {
                        engine.clear_request_cache(id);
                    }
                }
            }
        }
    }
    println!("[SCHEDULER] Inference worker stopped");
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
