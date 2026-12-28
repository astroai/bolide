use std::io;
use std::path::Path;

/// Why something could not be done, and what Python raises for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The caller asked for something impossible: `ValueError`.
    Argument(String),
    /// Text has bytes that mean nothing in its encoding: `UnicodeError`, which is a `ValueError` too.
    Encoding(String),
    /// A file is damaged, or cannot be read or written: `OSError`.
    File(String),
    /// There is no such file: `FileNotFoundError`.
    Missing(String),
    /// The caller may not do this with the file: `PermissionError`.
    Forbidden(String),
    /// A file holds something that nobody has taught us yet: `NotImplementedError`.
    Unsupported(String),
    /// There is no room for a result: `MemoryError`.
    Memory(String),
    /// A fault of ours: `RuntimeError`.
    Internal(String),
}

/// What a function of this crate gives, and most of those that stand on it.
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// What the system said about a file.
    pub fn io(path: &Path, error: &io::Error) -> Error {
        let text = format!("{}: {error}", path.display());
        match error.kind() {
            io::ErrorKind::NotFound => Error::Missing(text),
            io::ErrorKind::PermissionDenied => Error::Forbidden(text),
            io::ErrorKind::OutOfMemory => Error::Memory(text),
            _ => Error::File(text),
        }
    }

    /// What went wrong, without its kind.
    pub fn text(&self) -> &str {
        match self {
            Error::Argument(text)
            | Error::Encoding(text)
            | Error::File(text)
            | Error::Missing(text)
            | Error::Forbidden(text)
            | Error::Unsupported(text)
            | Error::Memory(text)
            | Error::Internal(text) => text,
        }
    }

    /// The same error with something in front of its text, such as where in a file it happened.
    pub fn at(self, place: impl std::fmt::Display) -> Error {
        let put = |text| format!("{place}: {text}");
        match self {
            Error::Argument(text) => Error::Argument(put(text)),
            Error::Encoding(text) => Error::Encoding(put(text)),
            Error::File(text) => Error::File(put(text)),
            Error::Missing(text) => Error::Missing(put(text)),
            Error::Forbidden(text) => Error::Forbidden(put(text)),
            Error::Unsupported(text) => Error::Unsupported(put(text)),
            Error::Memory(text) => Error::Memory(put(text)),
            Error::Internal(text) => Error::Internal(put(text)),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.text())
    }
}

impl std::error::Error for Error {}
