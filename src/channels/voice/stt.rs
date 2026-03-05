//! STT adapter for the voice pipeline.
//!
//! Calls a local faster-whisper HTTP sidecar to transcribe audio.

use anyhow::{Context, Result};
use serde::Deserialize;

/// Response from the STT sidecar.
#[derive(Debug, Deserialize)]
struct SttResponse {
    text: String,
}

/// Transcribe raw 16-bit PCM audio via the local sidecar HTTP endpoint.
///
/// `pcm_bytes` should be raw 16-bit signed little-endian PCM at 16 kHz mono.
/// Returns the transcribed text (may be empty for silence).
pub async fn transcribe(stt_url: &str, pcm_bytes: Vec<u8>) -> Result<String> {
    let client = reqwest::Client::new();
    let resp = client
        .post(stt_url)
        .header("content-type", "application/octet-stream")
        .body(pcm_bytes)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .context("STT sidecar request failed")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("STT sidecar returned {status}: {body}");
    }

    let stt: SttResponse = resp
        .json()
        .await
        .context("Failed to parse STT sidecar response")?;

    Ok(stt.text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stt_response_deserializes() {
        let json = r#"{"text":"你好世界"}"#;
        let resp: SttResponse = serde_json::from_str(json).unwrap();
        assert_eq!(resp.text, "你好世界");
    }
}
