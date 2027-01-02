//! Send one JPEG or PNG at a time to a local Spaniel engine.
//! See `examples/measure.rs` for a complete session with a live prompt edit.
use serde_json::{json, Value};
use std::{fmt, time::Duration};
use ureq::{http::Request, Agent};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
type Result<T> = std::result::Result<T, Error>;

/// Downcast an error to `ApiError` to inspect a refusal from the server.
#[derive(Debug)]
pub struct ApiError {
    pub status: u16,
    pub details: Value,
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "spaniel: HTTP {} {}: {}",
            self.status, self.details["code"], self.details["message"]
        )
    }
}

impl std::error::Error for ApiError {}

/// Independent timeline. Call `close` to collect any final verdict.
pub struct Stream {
    agent: Agent,
    url: String,
    token: String,
    seq: u64,
    version: u64,
    end: Option<Value>,
}

impl Stream {
    /// Open a stream on loopback. Use port 8765 and an empty token for the default service.
    pub fn open(port: u16, token: &str, questions: &[Value]) -> Result<Self> {
        let config = Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(120)))
            .build();
        let mut stream = Self {
            agent: config.into(),
            url: format!("http://127.0.0.1:{port}/v1/streams"),
            token: token.to_owned(),
            seq: 0,
            version: 1,
            end: None,
        };
        let created = stream.request(
            "POST",
            "",
            "application/json",
            &serde_json::to_vec(&json!({"questions": questions}))?,
        )?;
        let id = created["id"].as_str().ok_or("missing stream ID")?;
        stream.url.push_str(&format!("/{id}"));
        stream.adopt(&created, "next_seq")?;
        Ok(stream)
    }

    fn adopt(&mut self, reply: &Value, next: &str) -> Result<()> {
        let seq = reply[next].as_u64().ok_or("missing sequence")?;
        let version = reply["version"].as_u64().ok_or("missing version")?;
        (self.seq, self.version) = (seq, version);
        Ok(())
    }

    fn request(&self, method: &str, path: &str, mime: &str, data: &[u8]) -> Result<Value> {
        if self.end.is_some() {
            return Err("stream is closed".into());
        }
        let mut builder = Request::builder()
            .method(method)
            .uri(format!("{}{path}", self.url));
        if !self.token.is_empty() {
            builder = builder.header("Authorization", format!("Bearer {}", self.token));
        }
        if !mime.is_empty() {
            builder = builder.header("Content-Type", mime);
        }
        let mut response = self.agent.run(builder.body(data)?)?;
        let body: Value = response.body_mut().read_json()?;
        if !response.status().is_success() {
            return Err(ApiError {
                status: response.status().as_u16(),
                details: body["error"].clone(),
            }
            .into());
        }
        Ok(body)
    }

    /// Use `None` for the server clock. Repeat an identical call after a lost reply.
    pub fn send(&mut self, image: &[u8], time_ms: Option<u64>, gap: bool) -> Result<Value> {
        let mime = if image.starts_with(b"\x89PNG") {
            "image/png"
        } else {
            "image/jpeg"
        };
        let mut path = format!(
            "/frames?seq={}&version={}&gap={gap}",
            self.seq, self.version
        );
        if let Some(ms) = time_ms {
            path.push_str(&format!("&time_ms={ms}"));
        }
        let result = self.request("POST", &path, mime, image)?;
        self.seq += 1;
        Ok(result)
    }

    /// Return current metadata and adopt its counters, skipping unacknowledged frame results.
    pub fn refresh(&mut self) -> Result<Value> {
        let current = self.request("GET", "", "", &[])?;
        self.adopt(&current, "next_seq")?;
        Ok(current)
    }

    /// Replace the full question set, preserving votes for unchanged entries.
    pub fn replace(&mut self, questions: &[Value]) -> Result<Value> {
        let data = serde_json::to_vec(&json!({"questions":questions, "version":self.version}))?;
        let result = self.request("PUT", "/questions", "application/json", &data)?;
        self.adopt(&result, "seq")?;
        Ok(result)
    }

    /// Clear votes and partial comparisons while retaining this session and clock.
    pub fn disconnect(&mut self) -> Result<Value> {
        let path = format!("/gap?version={}", self.version);
        let result = self.request("POST", &path, "", &[])?;
        self.adopt(&result, "seq")?;
        Ok(result)
    }

    /// Release the stream and return any unresolved before/after verdict.
    pub fn close(&mut self) -> Result<Value> {
        if let Some(end) = &self.end {
            return Ok(end.clone());
        }
        let result = self.request("DELETE", "", "", &[])?;
        self.end = Some(result.clone());
        Ok(result)
    }
}
