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
use crate::tools::claude_code::{ClaudeCodeEventKind, ClaudeCodeTool};
use crate::tools::traits::Tool;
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
use serde_json::json;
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

/// Check if text is a Claude Code command.
/// Supported prefixes: "claude:", "/claude ", "claude "
fn parse_claude_command(text: &str) -> Option<(&str, Option<&str>)> {
    let text = text.trim();
    let rest = if let Some(r) = text.strip_prefix("claude:") {
        r.trim()
    } else if let Some(r) = text.strip_prefix("/claude ") {
        r.trim()
    } else if let Some(r) = text.strip_prefix("claude ") {
        // Only match if it looks like a task (not just conversation containing "claude")
        let r = r.trim();
        if r.len() < 5 {
            return None;
        }
        r
    } else {
        return None;
    };

    if rest.is_empty() {
        return None;
    }

    // Check for variant prefix: "duo:" or "glm:"
    if let Some(task) = rest.strip_prefix("duo:") {
        Some((task.trim(), Some("duo")))
    } else if let Some(task) = rest.strip_prefix("glm:") {
        Some((task.trim(), Some("glm")))
    } else {
        Some((rest, None))
    }
}

/// Run a Claude Code task, streaming progress to the WS client.
async fn run_claude_code_task(
    state: &AppState,
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    task: &str,
    variant: Option<&str>,
) {
    let config = state.config.lock().claude_code.clone();
    if !config.enabled {
        send_msg(
            sender,
            &ServerMessage::Error {
                message: "Claude Code is not enabled in config".into(),
            },
        )
        .await;
        set_state(sender, VoiceState::Idle).await;
        return;
    }

    let tool = ClaudeCodeTool::new(config.clone());
    let mut progress_rx = tool.subscribe();

    let variant_str = variant.unwrap_or(&config.default_variant).to_string();
    let task_str = task.to_string();

    // Generate task_id for this invocation
    let task_id = uuid::Uuid::new_v4().to_string();

    // Notify client that task has started
    send_msg(
        sender,
        &ServerMessage::ClaudeCodeStarted {
            task_id: task_id.clone(),
            task: task_str.clone(),
            variant: variant_str.clone(),
        },
    )
    .await;

    // Spawn tool execution
    let args = json!({
        "task": task_str,
        "variant": variant_str,
    });
    let mut tool_handle = tokio::spawn(async move { tool.execute(args).await });

    // Forward progress events to WS client
    loop {
        tokio::select! {
            event = progress_rx.recv() => {
                match event {
                    Ok(evt) => {
                        let msg = match &evt.event {
                            ClaudeCodeEventKind::Assistant { text } => {
                                ServerMessage::ClaudeCodeProgress {
                                    task_id: evt.task_id.clone(),
                                    event_type: "assistant".into(),
                                    summary: text.clone(),
                                }
                            }
                            ClaudeCodeEventKind::ToolUse { tool, summary } => {
                                ServerMessage::ClaudeCodeProgress {
                                    task_id: evt.task_id.clone(),
                                    event_type: "tool_use".into(),
                                    summary: format!("[{tool}] {summary}"),
                                }
                            }
                            ClaudeCodeEventKind::ToolResult { output } => {
                                ServerMessage::ClaudeCodeProgress {
                                    task_id: evt.task_id.clone(),
                                    event_type: "tool_result".into(),
                                    summary: output.clone(),
                                }
                            }
                            ClaudeCodeEventKind::Completed { result } => {
                                ServerMessage::ClaudeCodeCompleted {
                                    task_id: evt.task_id.clone(),
                                    result: result.clone(),
                                }
                            }
                            ClaudeCodeEventKind::Failed { error } => {
                                ServerMessage::ClaudeCodeFailed {
                                    task_id: evt.task_id.clone(),
                                    error: error.clone(),
                                }
                            }
                        };
                        send_msg(sender, &msg).await;

                        // Break on terminal events
                        if matches!(
                            evt.event,
                            ClaudeCodeEventKind::Completed { .. }
                                | ClaudeCodeEventKind::Failed { .. }
                        ) {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        warn!("Claude Code progress: skipped {n} events");
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        break;
                    }
                }
            }
            result = &mut tool_handle => {
                // Tool finished — process any remaining result
                match result {
                    Ok(Ok(tool_result)) => {
                        if tool_result.success {
                            send_msg(sender, &ServerMessage::ClaudeCodeCompleted {
                                task_id: task_id.clone(),
                                result: tool_result.output,
                            }).await;
                        } else {
                            send_msg(sender, &ServerMessage::ClaudeCodeFailed {
                                task_id: task_id.clone(),
                                error: tool_result.error.unwrap_or_default(),
                            }).await;
                        }
                    }
                    Ok(Err(e)) => {
                        send_msg(sender, &ServerMessage::ClaudeCodeFailed {
                            task_id: task_id.clone(),
                            error: format!("Tool error: {e}"),
                        }).await;
                    }
                    Err(e) => {
                        send_msg(sender, &ServerMessage::ClaudeCodeFailed {
                            task_id: task_id.clone(),
                            error: format!("Task panicked: {e}"),
                        }).await;
                    }
                }
                break;
            }
        }
    }

    set_state(sender, VoiceState::Idle).await;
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
                // Check for Claude Code command prefix
                if let Some((task, variant)) = parse_claude_command(&text) {
                    run_claude_code_task(&state, &mut sender, task, variant).await;
                } else {
                    // Normal LLM flow
                    process_llm(
                        &state,
                        &mut sender,
                        &mut history,
                        &mut cancel_token,
                        &text,
                    )
                    .await;
                }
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
                        // Route: Claude Code command or normal LLM
                        if let Some((task, variant)) = parse_claude_command(&text) {
                            run_claude_code_task(&state, &mut sender, task, variant).await;
                        } else {
                            process_llm(
                                &state,
                                &mut sender,
                                &mut history,
                                &mut cancel_token,
                                &text,
                            )
                            .await;
                        }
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
