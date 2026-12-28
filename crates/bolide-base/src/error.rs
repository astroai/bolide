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

    /// The same error with something in front of its text, such as the name of the file. If its text begins with that
    /// already, as in errors of opening a file, it stays as it is.
    pub fn at(self, place: impl std::fmt::Display) -> Error {
        let place = format!("{place}: ");
        if self.text().starts_with(&place) {
            return self;
        }
        let put = |text: String| place + &text;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Whoever says where an error happened changes nothing about what kind of error it is, on which the exception of
    /// Python depends.
    #[test]
    fn a_place_in_front_keeps_the_kind() {
        let kinds = [
            Error::Argument,
            Error::Encoding,
            Error::File,
            Error::Missing,
            Error::Forbidden,
            Error::Unsupported,
            Error::Memory,
            Error::Internal,
        ];
        for kind in kinds {
            let (before, after) = (kind("why".into()), kind("why".into()).at("table 3"));
            assert_eq!((before.text(), after.to_string().as_str()), ("why", "table 3: why"));
            assert_eq!(
                std::mem::discriminant(&before),
                std::mem::discriminant(&after),
                "{before:?}"
            );
        }
    }

    #[test]
    fn a_place_is_named_once() {
        let error = Error::io(Path::new("a.data"), &io::Error::from_raw_os_error(libc::EISDIR));
        let text = error.text().to_string();
        assert_eq!(error.at("a.data").text(), text);
        assert_eq!(
            Error::File("a.data is short".into()).at("a.data").text(),
            "a.data: a.data is short"
        );
    }

    #[test]
    fn what_the_system_says_has_a_kind() {
        let path = Path::new("a.data");
        let of = |number| Error::io(path, &io::Error::from_raw_os_error(number));
        assert!(matches!(of(libc::ENOENT), Error::Missing(text) if text.starts_with("a.data: ")));
        assert!(matches!(of(libc::EACCES), Error::Forbidden(_)) && matches!(of(libc::EPERM), Error::Forbidden(_)));
        assert!(matches!(of(libc::ENOMEM), Error::Memory(_)));
        assert!(matches!(of(libc::EIO), Error::File(_)) && matches!(of(libc::ENOSPC), Error::File(_)));
    }
}
