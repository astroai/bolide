//! The functions for Python. The package torchfits is built on them, and checks what its users ask for.

mod file;
mod headers;
mod images;
mod lists;
mod progress;
mod tables;
mod texts;
mod writing;

use std::sync::Arc;

use bolide_base::{Error, Version};
use pyo3::exceptions::{PyMemoryError, PyNotImplementedError, PyRuntimeError, PyUnicodeError, PyValueError};
use pyo3::prelude::*;

use crate::{Fits, Hdu};

/// Adds the functions for FITS files to a module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    headers::register(module)?;
    images::register(module)?;
    file::register(module)?;
    tables::register(module)?;
    progress::register(module)?;
    lists::register(module)?;
    texts::register(module)?;
    writing::register(module)
}

/// What Python raises. The users of torchfits have always caught a `RuntimeError` for everything about a file.
pub fn raised(error: Error) -> PyErr {
    match error {
        Error::Argument(text) => PyValueError::new_err(text),
        Error::Encoding(text) => PyUnicodeError::new_err(text),
        Error::Unsupported(text) => PyNotImplementedError::new_err(text),
        Error::Memory(text) => PyMemoryError::new_err(text),
        Error::File(text) | Error::Missing(text) | Error::Forbidden(text) | Error::Internal(text) => {
            PyRuntimeError::new_err(text)
        }
    }
}

/// Do something without Python, so that other threads of the caller go on meanwhile.
fn away<T: Send>(py: Python<'_>, work: impl FnOnce() -> bolide_base::Result<T> + Send) -> PyResult<T> {
    py.detach(work).map_err(raised)
}

fn hdu_of(py: Python<'_>, path: &str, hdu: i64, reader: &str) -> PyResult<Arc<Hdu>> {
    away(py, || Fits::open(path)?.hdu(hdu, reader))
}

/// (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns), as `os.stat` gives them.
type VersionTuple = (u64, u64, u64, i64, i64);

fn version_tuple(version: Option<Version>) -> Option<VersionTuple> {
    version.map(|v| (v.device, v.inode, v.size, v.modified_ns, v.changed_ns))
}
