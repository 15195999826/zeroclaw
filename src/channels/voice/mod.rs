//! Voice pipeline channel — browser-side audio/VAD + server-side STT + streaming LLM.
//!
//! This module handles the `/ws/voice` WebSocket endpoint. Audio capture and VAD
//! run in the browser; the server receives completed speech segments (PCM), sends
//! them to a local STT sidecar, then streams LLM responses back.

pub mod stt;

use serde::{Deserialize, Serialize};

// ── WS protocol types ───────────────────────────────────────────

/// Messages sent from the browser client to the server.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMessage {
    /// VAD detected end of speech — carries complete audio as base64 PCM.
    VadEnd {
        /// Base64-encoded 16-bit signed LE PCM at 16 kHz mono.
        pcm: String,
    },
    /// Text input from keyboard mode.
    TextInput { text: String },
    /// Cancel the current LLM response (barge-in).
    Cancel,
}

/// Voice pipeline state, broadcast to the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceState {
    Idle,
    Recording,
    Transcribing,
    Thinking,
    Responding,
}

impl std::fmt::Display for VoiceState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Idle => write!(f, "idle"),
            Self::Recording => write!(f, "recording"),
            Self::Transcribing => write!(f, "transcribing"),
            Self::Thinking => write!(f, "thinking"),
            Self::Responding => write!(f, "responding"),
        }
    }
}

/// Messages sent from the server to the browser client.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMessage {
    /// Pipeline state transition.
    #[serde(rename = "state_changed")]
    StateChanged { state: VoiceState },
    /// STT transcription result.
    #[serde(rename = "stt.result")]
    SttResult { text: String },
    /// Streaming LLM text delta.
    #[serde(rename = "llm.delta")]
    LlmDelta { text: String },
    /// LLM response complete.
    #[serde(rename = "llm.done")]
    LlmDone { full_response: String },
    /// Error.
    Error { message: String },

    // ── Claude Code task events ─────────────────────────────────
    /// A Claude Code programming task has started.
    #[serde(rename = "claude_code.started")]
    ClaudeCodeStarted {
        task_id: String,
        task: String,
        variant: String,
    },
    /// Progress event from a running Claude Code task.
    #[serde(rename = "claude_code.progress")]
    ClaudeCodeProgress {
        task_id: String,
        /// "assistant" | "tool_use" | "tool_result"
        event_type: String,
        summary: String,
    },
    /// Claude Code task completed successfully.
    #[serde(rename = "claude_code.completed")]
    ClaudeCodeCompleted {
        task_id: String,
        result: String,
    },
    /// Claude Code task failed.
    #[serde(rename = "claude_code.failed")]
    ClaudeCodeFailed {
        task_id: String,
        error: String,
    },
}
