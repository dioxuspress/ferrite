use std::fmt;

/// Typed error surface shared across all Ferrite crates.
#[derive(Debug)]
pub enum FerriteError {
  Io(std::io::Error),
  Json(serde_json::Error),
  SafeTensors(safetensors::SafeTensorError),
  Format(String),
  Dimension(String),
  Parity(String),
  Runtime(String),
}

impl fmt::Display for FerriteError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Io(err) => write!(f, "I/O error: {err}"),
      Self::Json(err) => write!(f, "JSON error: {err}"),
      Self::SafeTensors(err) => write!(f, "SafeTensors error: {err}"),
      Self::Format(msg) => write!(f, "format error: {msg}"),
      Self::Dimension(msg) => write!(f, "dimension mismatch: {msg}"),
      Self::Parity(msg) => write!(f, "numerical parity error: {msg}"),
      Self::Runtime(msg) => write!(f, "runtime error: {msg}"),
    }
  }
}

impl std::error::Error for FerriteError {
  fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
    match self {
      Self::Io(err) => Some(err),
      Self::Json(err) => Some(err),
      Self::SafeTensors(err) => Some(err),
      Self::Format(_) | Self::Dimension(_) | Self::Parity(_) | Self::Runtime(_) => None,
    }
  }
}

impl From<std::io::Error> for FerriteError {
  fn from(err: std::io::Error) -> Self {
    Self::Io(err)
  }
}

impl From<serde_json::Error> for FerriteError {
  fn from(err: serde_json::Error) -> Self {
    Self::Json(err)
  }
}

impl From<safetensors::SafeTensorError> for FerriteError {
  fn from(err: safetensors::SafeTensorError) -> Self {
    Self::SafeTensors(err)
  }
}

pub type FerriteResult<T> = Result<T, FerriteError>;
