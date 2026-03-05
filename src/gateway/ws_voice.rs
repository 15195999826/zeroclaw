//! WebSocket voice pipeline handler — `/ws/voice`.
//!
//! Protocol:
//! ```text
//! Client -> Server (JSON): {"type":"vad_end","pcm":"<base64>"}
//! Client -> Server (JSON): {"type":"text_input","text":"..."}
//! Client -> Server (JSON): {"type":"cancel"}
//! Server -> Client (JSON): {"type":"state_changed","state":"idle|recording|transcribing|thinking|responding"}
//! Server -> Client (JSON): {"type":"stt.result","text":"..."}
//! Server -> Client (JSON): {"type":"llm.delta","text":"..."}
//! Server -> Client (JSON): {"type":"llm.done","full_response":"..."}
//! Server -> Client (JSON): {"type":"error","message":"..."}
//! ```

use super::AppState;
use crate::channels::voice::{ClientMessage, ServerMessage, VoiceState};
use axum::{
    extract::{
        ws::{Message, WebSocket},
        Query, State, WebSocketUpgrade,
    },
    response::IntoResponse,
};
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

#[derive(Deserialize)]
pub struct WsVoiceQuery {
    pub token: Option<String>,
}

/// GET /ws/voice — WebSocket upgrade for voice pipeline.
pub async fn handle_ws_voice(
    State(state): State<AppState>,
    Query(params): Query<WsVoiceQuery>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    // Auth check (same as ws_chat)
    if state.pairing.require_pairing() {
        let token = params.token.as_deref().unwrap_or("");
        if !state.pairing.is_authenticated(token) {
            return (
                axum::http::StatusCode::UNAUTHORIZED,
                "Unauthorized — provide ?token=<bearer_token>",
            )
                .into_response();
        }
    }

    // Check if voice is enabled
    if !state.config.lock().voice.enabled {
        return (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "Voice pipeline is not enabled in config",
        )
            .into_response();
    }

    ws.on_upgrade(move |socket| handle_voice_socket(socket, state))
        .into_response()
}

/// Send a server message as JSON text frame.
async fn send_msg(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    msg: &ServerMessage,
) {
    if let Ok(json) = serde_json::to_string(msg) {
        let _ = sender.send(Message::Text(json.into())).await;
    }
}

/// Send a state change and log it.
async fn set_state(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    new_state: VoiceState,
) {
    debug!("voice state → {new_state}");
    send_msg(sender, &ServerMessage::StateChanged { state: new_state }).await;
}

async fn handle_voice_socket(socket: WebSocket, state: AppState) {
    let (mut sender, mut receiver) = socket.split();
    let mut cancel_token: Option<CancellationToken> = None;
    // Conversation history for multi-turn
    let mut history: Vec<crate::providers::ChatMessage> = Vec::new();

    info!("Voice WS client connected");
    set_state(&mut sender, VoiceState::Idle).await;

    while let Some(msg) = receiver.next().await {
        let text = match msg {
            Ok(Message::Text(t)) => t,
            Ok(Message::Close(_)) => break,
            Err(e) => {
                warn!("Voice WS error: {e}");
                break;
            }
            _ => continue,
        };

        // Parse client message
        let client_msg: ClientMessage = match serde_json::from_str(&text) {
            Ok(m) => m,
            Err(e) => {
                send_msg(
                    &mut sender,
                    &ServerMessage::Error {
                        message: format!("Invalid JSON: {e}"),
                    },
                )
                .await;
                continue;
            }
        };

        match client_msg {
            ClientMessage::Cancel => {
                if let Some(token) = cancel_token.take() {
                    token.cancel();
                    info!("Voice: barge-in cancel");
                }
                set_state(&mut sender, VoiceState::Idle).await;
            }
            ClientMessage::TextInput { text } => {
                let text = text.trim().to_string();
                if text.is_empty() {
                    continue;
                }
                // Skip STT, go directly to LLM
                process_llm(
                    &state,
                    &mut sender,
                    &mut history,
                    &mut cancel_token,
                    &text,
                )
                .await;
            }
            ClientMessage::VadEnd { pcm } => {
                // Cancel any in-progress response (barge-in)
                if let Some(token) = cancel_token.take() {
                    token.cancel();
                }

                set_state(&mut sender, VoiceState::Transcribing).await;

                // Decode base64 PCM
                let pcm_bytes =
                    match base64::engine::general_purpose::STANDARD.decode(&pcm) {
                        Ok(b) => b,
                        Err(e) => {
                            send_msg(
                                &mut sender,
                                &ServerMessage::Error {
                                    message: format!("Base64 decode error: {e}"),
                                },
                            )
                            .await;
                            set_state(&mut sender, VoiceState::Idle).await;
                            continue;
                        }
                    };

                if pcm_bytes.len() < 3200 {
                    // Less than 0.1s of 16kHz 16-bit audio — skip
                    set_state(&mut sender, VoiceState::Idle).await;
                    continue;
                }

                // Call STT sidecar
                let stt_url = state.config.lock().voice.stt_url.clone();
                match crate::channels::voice::stt::transcribe(&stt_url, pcm_bytes).await {
                    Ok(text) if text.is_empty() => {
                        debug!("Voice: STT returned empty text");
                        set_state(&mut sender, VoiceState::Idle).await;
                        continue;
                    }
                    Ok(text) => {
                        info!("Voice STT: {text}");
                        send_msg(&mut sender, &ServerMessage::SttResult { text: text.clone() })
                            .await;
                        // Process with LLM
                        process_llm(
                            &state,
                            &mut sender,
                            &mut history,
                            &mut cancel_token,
                            &text,
                        )
                        .await;
                    }
                    Err(e) => {
                        error!("Voice STT error: {e}");
                        send_msg(
                            &mut sender,
                            &ServerMessage::Error {
                                message: format!("STT error: {e}"),
                            },
                        )
                        .await;
                        set_state(&mut sender, VoiceState::Idle).await;
                    }
                }
            }
        }
    }

    info!("Voice WS client disconnected");
}

/// Run LLM streaming and push deltas to the WS client.
async fn process_llm(
    state: &AppState,
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    history: &mut Vec<crate::providers::ChatMessage>,
    cancel_token: &mut Option<CancellationToken>,
    user_text: &str,
) {
    use crate::providers::traits::{StreamChunk, StreamOptions};
    use crate::providers::ChatMessage;

    set_state(sender, VoiceState::Thinking).await;

    // Build system prompt
    let system_prompt = {
        let config_guard = state.config.lock();
        crate::channels::build_system_prompt(
            &config_guard.workspace_dir,
            &state.model,
            &[],
            &[],
            Some(&config_guard.identity),
            None,
        )
    };

    // Append user message to history
    history.push(ChatMessage::user(user_text));

    // Build messages for the provider
    let mut messages = vec![ChatMessage::system(&system_prompt)];
    messages.extend(history.iter().cloned());

    // Prepare multimodal if needed
    let multimodal_config = state.config.lock().multimodal.clone();
    let prepared = match crate::multimodal::prepare_messages_for_provider(
        &messages,
        &multimodal_config,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => {
            let sanitized = crate::providers::sanitize_api_error(&e.to_string());
            send_msg(
                sender,
                &ServerMessage::Error {
                    message: format!("Prep error: {sanitized}"),
                },
            )
            .await;
            set_state(sender, VoiceState::Idle).await;
            return;
        }
    };

    // Create cancellation token for barge-in
    let token = CancellationToken::new();
    *cancel_token = Some(token.clone());

    set_state(sender, VoiceState::Responding).await;

    // Stream LLM response
    let options = StreamOptions::new(true);
    let mut stream = state.provider.stream_chat_with_history(
        &prepared.messages,
        &state.model,
        state.temperature,
        options,
    );

    let mut full_response = String::new();

    loop {
        tokio::select! {
            _ = token.cancelled() => {
                debug!("Voice: LLM stream cancelled (barge-in)");
                break;
            }
            chunk = stream.next() => {
                match chunk {
                    Some(Ok(StreamChunk { delta, is_final, .. })) => {
                        if !delta.is_empty() {
                            full_response.push_str(&delta);
                            send_msg(sender, &ServerMessage::LlmDelta { text: delta }).await;
                        }
                        if is_final {
                            break;
                        }
                    }
                    Some(Err(e)) => {
                        error!("Voice LLM stream error: {e}");
                        send_msg(
                            sender,
                            &ServerMessage::Error {
                                message: format!("LLM error: {e}"),
                            },
                        )
                        .await;
                        break;
                    }
                    None => break,
                }
            }
        }
    }

    // If we have a response, send done and update history
    if !full_response.is_empty() {
        send_msg(
            sender,
            &ServerMessage::LlmDone {
                full_response: full_response.clone(),
            },
        )
        .await;

        // Add assistant response to conversation history
        history.push(ChatMessage::assistant(&full_response));

        // Trim history to keep it manageable
        const MAX_VOICE_HISTORY: usize = 30;
        if history.len() > MAX_VOICE_HISTORY {
            let drain = history.len() - MAX_VOICE_HISTORY;
            history.drain(..drain);
        }
    }

    *cancel_token = None;
    set_state(sender, VoiceState::Idle).await;
}
