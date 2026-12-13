use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use tokenizers::Tokenizer;

use axum::response::sse::{Event, Sse};
use futures::stream::Stream;
use std::convert::Infallible;
use tokio_stream::wrappers::UnboundedReceiverStream;
use futures::StreamExt;

use crate::inference::ModelHandle;

// EOS token used to stop generation when the model finishes its response
pub const EOS_TOKEN: u32 = 151645;

#[derive(Clone)]
pub struct AppState {
    // shared model handle; the mutex prevents multiple requests from using it at once
    pub model: Arc<tokio::sync::Mutex<ModelHandle>>,

    // tokenizer can be shared directly since it does not need mutable access here
    pub tokenizer: Arc<Tokenizer>,
}

// expected JSON fields sent by the client
#[derive(serde::Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,

    // use 50 as the default when max_new_tokens is not provided
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: usize,
}

// default generation length
fn default_max_new_tokens() -> usize {
    50
}

// JSON response returned after generation completes
#[derive(serde::Serialize)]
pub struct GenerateResponse {
    pub text: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub elapsed_ms: u128,
}

// custom error type so the API can return meaningful HTTP status codes and messages
pub struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    // use this when the client sends an invalid request
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    // use this when something fails while processing a valid request
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
        }
    }
}

// convert ApiError into an HTTP response with a JSON error body
impl IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        let body = serde_json::json!({ "error": self.message });
        (self.status, Json(body)).into_response()
    }
}

// wrap the user's input in the chat format expected by Qwen
fn build_chat_prompt(user: &str) -> String {
    format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        user
    )
}

// handler for the text generation endpoint
pub async fn generate(
    State(state): State<AppState>,
    Json(req): Json<GenerateRequest>,
) -> Result<Json<GenerateResponse>, ApiError> {
    // reject requests that contain only whitespace or no prompt at all
    if req.prompt.trim().is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }

    // keep generation length within a reasonable limit
    if req.max_new_tokens == 0 || req.max_new_tokens > 512 {
        return Err(ApiError::bad_request("max_new_tokens must be in 1..=512"));
    }

    // format the prompt and convert it into token IDs before passing it to the model
    let templated = build_chat_prompt(&req.prompt);
    let encoding = state
        .tokenizer
        .encode(templated.as_str(), true)
        .map_err(|e| ApiError::internal(format!("tokenize: {e}")))?;
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();

    // start measuring time for this request
    let start = std::time::Instant::now();

    // acquire exclusive access to the model handle for inference
    let mut handle = state.model.lock().await;

    // run generation using the inference implementation
    let generated = crate::inference::generate_blocking(
        &mut handle,
        &state.tokenizer,
        &prompt_ids,
        req.max_new_tokens,
        EOS_TOKEN,
    )
    .map_err(|e| ApiError::internal(format!("generate: {e}")))?;

    // release the model lock before decoding the generated tokens
    drop(handle);

    // measure the time taken by the request
    let elapsed = start.elapsed();

    // convert generated token IDs back into readable text
    let text = state
        .tokenizer
        .decode(&generated, true)
        .map_err(|e| ApiError::internal(format!("decode: {e}")))?;

    // return the generated text along with basic usage and timing information
    Ok(Json(GenerateResponse {
        text,
        prompt_tokens: prompt_ids.len(),
        generated_tokens: generated.len(),
        elapsed_ms: elapsed.as_millis(),
    }))
}

// handler for the streaming text generation endpoint
pub async fn generate_stream(
    State(state): State<AppState>,
    Json(req): Json<GenerateRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, ApiError> {
    // reject requests that contain only whitespace or no prompt at all
    if req.prompt.trim().is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }

    // keep generation length within a reasonable limit
    if req.max_new_tokens == 0 || req.max_new_tokens > 512 {
        return Err(ApiError::bad_request("max_new_tokens must be in 1..=512"));
    }

    // format the prompt and convert it into token IDs before passing it to the model
    let templated = build_chat_prompt(&req.prompt);
    let encoding = state
        .tokenizer
        .encode(templated.as_str(), true)
        .map_err(|e| ApiError::internal(format!("tokenize: {e}")))?;
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();

        // unbounded channel: the generation callback is synchronous and cannot await
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    let model = state.model.clone();
    let tokenizer = state.tokenizer.clone();
    let max_new_tokens = req.max_new_tokens;

    tokio::spawn(async move {
        // acquire exclusive access to the model handle
        let mut handle = model.lock().await;

        // run generation, forwarding each text delta through the channel
        let result = crate::inference::generate(
            &mut handle,
            &tokenizer,
            &prompt_ids,
            max_new_tokens,
            EOS_TOKEN,
            |_token, delta| {
                // unbounded send is synchronous and never blocks the runtime
                tx.send(delta.to_string())
                    .map_err(|e| anyhow::anyhow!("stream send failed: {e}"))
            },
        );

        // report generation errors as a final SSE event instead of an HTTP error
        if let Err(e) = result {
            let _ = tx.send(format!("{{\"error\":\"{e}\"}}"));
        }

        // signal completion to the client
        let _ = tx.send("[DONE]".to_string());
        // dropping tx closes the stream, which ends the SSE response
    });

    // convert the channel receiver into a stream of SSE events
    let stream = UnboundedReceiverStream::new(rx).map(|delta| {
        Ok(Event::default().data(delta))
    });

    Ok(Sse::new(stream))
}