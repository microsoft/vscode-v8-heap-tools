use std::fmt;

/// Errors produced while parsing or indexing a heap snapshot. Untrusted
/// input never panics; it produces one of these instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The input is not well-formed JSON. `offset` is the byte offset at
    /// which the problem was detected.
    Syntax { offset: u64, message: String },
    /// The input ended before the snapshot was complete.
    UnexpectedEof,
    /// The JSON is well-formed but does not describe a valid heap snapshot.
    Invalid(String),
    /// The snapshot exceeds the limits of this implementation (for example,
    /// more than 2^32 - 1 nodes or edges).
    TooLarge(String),
}

impl Error {
    pub(crate) fn invalid(msg: impl Into<String>) -> Self {
        Error::Invalid(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Syntax { offset, message } => {
                write!(f, "invalid JSON at byte {offset}: {message}")
            }
            Error::UnexpectedEof => write!(f, "unexpected end of heap snapshot"),
            Error::Invalid(m) => write!(f, "invalid heap snapshot: {m}"),
            Error::TooLarge(m) => write!(f, "heap snapshot too large: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T, E = Error> = std::result::Result<T, E>;
