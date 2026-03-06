//! Claude Code CLI integration tool.
//!
//! Invokes `claude` CLI as a subprocess with `--output-format stream-json`,
//! parsing stdout line-by-line to emit progress events via a broadcast channel.

use crate::tools::traits::{Tool, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::broadcast;
use tracing::{debug, error, info, warn};

// ── Config ──────────────────────────────────────────────────────

/// Configuration for the `[claude_code]` section in config.toml.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ClaudeCodeConfig {
    /// Enable the claude_code tool.
    #[serde(default)]
    pub enabled: bool,
    /// Default variant: "glm" (low-cost) or "duo" (high-quality).
    #[serde(default = "default_variant")]
    pub default_variant: String,
    /// Path to the GLM wrapper binary.
    #[serde(default = "default_glm_binary")]
    pub glm_binary: String,
    /// Path to the Duo wrapper binary.
    #[serde(default = "default_duo_binary")]
    pub duo_binary: String,
    /// Default working directory for tasks.
    #[serde(default = "default_working_dir")]
    pub default_working_dir: String,
    /// Maximum tool-call iterations for claude CLI.
    #[serde(default = "default_max_turns")]
    pub max_turns: u32,
    /// Timeout in seconds for a single task.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_variant() -> String {
    "glm".into()
}
fn default_glm_binary() -> String {
    shellexpand::tilde("~/bin/claude-glm").into_owned()
}
fn default_duo_binary() -> String {
    shellexpand::tilde("~/bin/claude-duo").into_owned()
}
fn default_working_dir() -> String {
    shellexpand::tilde("~/projects").into_owned()
}
fn default_max_turns() -> u32 {
    20
}
fn default_timeout_secs() -> u64 {
    300
}

impl Default for ClaudeCodeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            default_variant: default_variant(),
            glm_binary: default_glm_binary(),
            duo_binary: default_duo_binary(),
            default_working_dir: default_working_dir(),
            max_turns: default_max_turns(),
            timeout_secs: default_timeout_secs(),
        }
    }
}

// ── Progress events ─────────────────────────────────────────────

/// A progress event emitted during Claude Code task execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaudeCodeEvent {
    pub task_id: String,
    pub event: ClaudeCodeEventKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ClaudeCodeEventKind {
    /// LLM thinking/response text.
    Assistant { text: String },
    /// Tool invocation (Read, Edit, Bash, etc.).
    ToolUse { tool: String, summary: String },
    /// Tool execution result (truncated).
    ToolResult { output: String },
    /// Task completed with final result.
    Completed { result: String },
    /// Task failed.
    Failed { error: String },
}

// ── stream-json line parsing ────────────────────────────────────

/// Loosely parse a single line from `--output-format stream-json`.
/// Unknown event types are silently ignored (forward-compatible).
fn parse_stream_line(line: &str, task_id: &str) -> Option<ClaudeCodeEvent> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    let ty = v.get("type")?.as_str()?;

    let kind = match ty {
        "assistant" => {
            // {"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"..."}]}}
            let content = v
                .pointer("/message/content")
                .and_then(|c| {
                    if let Some(s) = c.as_str() {
                        Some(s.to_string())
                    } else if let Some(arr) = c.as_array() {
                        // content can be an array of blocks
                        let texts: Vec<&str> = arr
                            .iter()
                            .filter_map(|b| {
                                if b.get("type")?.as_str()? == "text" {
                                    b.get("text")?.as_str()
                                } else {
                                    None
                                }
                            })
                            .collect();
                        if texts.is_empty() {
                            None
                        } else {
                            Some(texts.join(""))
                        }
                    } else {
                        None
                    }
                })
                .unwrap_or_default();
            if content.is_empty() {
                return None;
            }
            ClaudeCodeEventKind::Assistant { text: content }
        }
        "tool_use" => {
            let tool_name = v
                .pointer("/tool/name")
                .or_else(|| v.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("unknown")
                .to_string();
            let input = v
                .pointer("/tool/input")
                .or_else(|| v.get("input"))
                .cloned()
                .unwrap_or(json!({}));
            // Build a short summary from tool input
            let summary = summarize_tool_input(&tool_name, &input);
            ClaudeCodeEventKind::ToolUse {
                tool: tool_name,
                summary,
            }
        }
        "tool_result" => {
            let output = v
                .pointer("/result/output")
                .or_else(|| v.get("content"))
                .and_then(|o| o.as_str())
                .unwrap_or("")
                .to_string();
            // Truncate long outputs
            let truncated = if output.len() > 200 {
                format!("{}...", &output[..200])
            } else {
                output
            };
            ClaudeCodeEventKind::ToolResult { output: truncated }
        }
        "result" => {
            let result_text = v
                .pointer("/result/output")
                .or_else(|| v.pointer("/result"))
                .and_then(|r| r.as_str())
                .unwrap_or("")
                .to_string();
            ClaudeCodeEventKind::Completed {
                result: result_text,
            }
        }
        _ => return None, // Unknown event type — ignore
    };

    Some(ClaudeCodeEvent {
        task_id: task_id.to_string(),
        event: kind,
    })
}

/// Create a short human-readable summary from a tool's input.
fn summarize_tool_input(tool_name: &str, input: &serde_json::Value) -> String {
    match tool_name {
        "Read" | "read" => input
            .get("file_path")
            .and_then(|p| p.as_str())
            .map(|p| p.to_string())
            .unwrap_or_default(),
        "Edit" | "edit" => input
            .get("file_path")
            .and_then(|p| p.as_str())
            .map(|p| p.to_string())
            .unwrap_or_default(),
        "Write" | "write" => input
            .get("file_path")
            .and_then(|p| p.as_str())
            .map(|p| p.to_string())
            .unwrap_or_default(),
        "Bash" | "bash" => input
            .get("command")
            .and_then(|c| c.as_str())
            .map(|c| {
                if c.len() > 80 {
                    format!("{}...", &c[..80])
                } else {
                    c.to_string()
                }
            })
            .unwrap_or_default(),
        "Glob" | "glob" => input
            .get("pattern")
            .and_then(|p| p.as_str())
            .map(|p| p.to_string())
            .unwrap_or_default(),
        "Grep" | "grep" => input
            .get("pattern")
            .and_then(|p| p.as_str())
            .map(|p| p.to_string())
            .unwrap_or_default(),
        _ => serde_json::to_string(input)
            .unwrap_or_default()
            .chars()
            .take(100)
            .collect(),
    }
}

// ── Tool implementation ─────────────────────────────────────────

/// Tool that invokes Claude Code CLI for multi-step programming tasks.
pub struct ClaudeCodeTool {
    config: ClaudeCodeConfig,
    /// Broadcast sender for progress events. Voice handler subscribes to this.
    progress_tx: broadcast::Sender<ClaudeCodeEvent>,
}

impl ClaudeCodeTool {
    pub fn new(config: ClaudeCodeConfig) -> Self {
        let (progress_tx, _) = broadcast::channel(256);
        Self {
            config,
            progress_tx,
        }
    }

    /// Subscribe to progress events (for the WS voice handler).
    pub fn subscribe(&self) -> broadcast::Receiver<ClaudeCodeEvent> {
        self.progress_tx.subscribe()
    }

    fn resolve_binary(&self, variant: &str) -> &str {
        match variant {
            "duo" => &self.config.duo_binary,
            _ => &self.config.glm_binary,
        }
    }
}

#[async_trait]
impl Tool for ClaudeCodeTool {
    fn name(&self) -> &str {
        "claude_code"
    }

    fn description(&self) -> &str {
        "Execute a multi-step programming task using Claude Code CLI. Use for: \
         multi-file refactoring, debugging with test execution, project-level code changes, \
         or any task requiring file system access and iterative reasoning. \
         NOT for simple questions or single-file edits (use delegate tool instead)."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "required": ["task"],
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Programming task description, e.g.: 'Fix timeout handling in stt_server.py'"
                },
                "variant": {
                    "type": "string",
                    "enum": ["glm", "duo"],
                    "default": "glm",
                    "description": "Claude Code variant: glm (fast, low-cost) or duo (high-quality)"
                },
                "working_dir": {
                    "type": "string",
                    "description": "Working directory (optional, defaults to configured value)"
                }
            }
        })
    }

    async fn execute(&self, args: serde_json::Value) -> anyhow::Result<ToolResult> {
        let task = args
            .get("task")
            .and_then(|t| t.as_str())
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: task"))?
            .to_string();

        let variant = args
            .get("variant")
            .and_then(|v| v.as_str())
            .unwrap_or(&self.config.default_variant)
            .to_string();

        let working_dir = args
            .get("working_dir")
            .and_then(|d| d.as_str())
            .unwrap_or(&self.config.default_working_dir)
            .to_string();
        let working_dir = shellexpand::tilde(&working_dir).into_owned();

        let binary = self.resolve_binary(&variant).to_string();
        let task_id = uuid::Uuid::new_v4().to_string();
        let max_turns = self.config.max_turns.to_string();
        let timeout = std::time::Duration::from_secs(self.config.timeout_secs);

        info!(
            task_id = %task_id,
            variant = %variant,
            binary = %binary,
            working_dir = %working_dir,
            "Starting Claude Code task"
        );

        // Spawn the child process
        let mut child = match Command::new(&binary)
            .args([
                "-p",
                &task,
                "--output-format",
                "stream-json",
                "--max-turns",
                &max_turns,
            ])
            .current_dir(&working_dir)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("Failed to spawn claude CLI ({binary}): {e}");
                error!("{msg}");
                return Ok(ToolResult {
                    success: false,
                    output: String::new(),
                    error: Some(msg),
                });
            }
        };

        let stdout = child
            .stdout
            .take()
            .expect("stdout was piped but missing");
        let reader = BufReader::new(stdout);
        let mut lines = reader.lines();

        let progress_tx = self.progress_tx.clone();
        let tid = task_id.clone();

        // Read stdout line-by-line with timeout
        let result = tokio::time::timeout(timeout, async {
            let mut final_result = String::new();
            let mut last_assistant_text = String::new();

            while let Ok(Some(line)) = lines.next_line().await {
                let line = line.trim().to_string();
                if line.is_empty() {
                    continue;
                }
                debug!(task_id = %tid, "stream-json: {line}");

                if let Some(event) = parse_stream_line(&line, &tid) {
                    match &event.event {
                        ClaudeCodeEventKind::Completed { result } => {
                            final_result = result.clone();
                        }
                        ClaudeCodeEventKind::Assistant { text } => {
                            last_assistant_text = text.clone();
                        }
                        _ => {}
                    }
                    // Send to subscribers (ignore error if no subscribers)
                    let _ = progress_tx.send(event);
                }
            }

            // If no explicit result event, use the last assistant text
            if final_result.is_empty() && !last_assistant_text.is_empty() {
                final_result = last_assistant_text;
            }
            final_result
        })
        .await;

        // Wait for process to exit
        let exit_status = child.wait().await;

        match result {
            Ok(final_result) => {
                let success = exit_status
                    .map(|s| s.success())
                    .unwrap_or(false);

                if success || !final_result.is_empty() {
                    info!(task_id = %task_id, "Claude Code task completed");
                    let _ = self.progress_tx.send(ClaudeCodeEvent {
                        task_id: task_id.clone(),
                        event: ClaudeCodeEventKind::Completed {
                            result: final_result.clone(),
                        },
                    });
                    Ok(ToolResult {
                        success: true,
                        output: final_result,
                        error: None,
                    })
                } else {
                    // Read stderr for error info
                    let stderr_msg = if let Some(mut stderr) = child.stderr.take() {
                        let mut buf = String::new();
                        use tokio::io::AsyncReadExt;
                        let _ = stderr.read_to_string(&mut buf).await;
                        buf
                    } else {
                        "Unknown error".into()
                    };
                    let msg = format!("Claude Code task failed: {stderr_msg}");
                    warn!(task_id = %task_id, "{msg}");
                    let _ = self.progress_tx.send(ClaudeCodeEvent {
                        task_id: task_id.clone(),
                        event: ClaudeCodeEventKind::Failed {
                            error: msg.clone(),
                        },
                    });
                    Ok(ToolResult {
                        success: false,
                        output: String::new(),
                        error: Some(msg),
                    })
                }
            }
            Err(_) => {
                // Timeout — child is killed by kill_on_drop
                let msg = format!(
                    "Claude Code task timed out after {}s",
                    self.config.timeout_secs
                );
                error!(task_id = %task_id, "{msg}");
                let _ = self.progress_tx.send(ClaudeCodeEvent {
                    task_id: task_id.clone(),
                    event: ClaudeCodeEventKind::Failed {
                        error: msg.clone(),
                    },
                });
                Ok(ToolResult {
                    success: false,
                    output: String::new(),
                    error: Some(msg),
                })
            }
        }
    }
}
