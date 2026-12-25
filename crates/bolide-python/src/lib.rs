//! `bolide._native`: arrays, threads and FITS files for Python.

use std::path::PathBuf;

use bolide_base::{file, files, memory, pool};
use pyo3::prelude::*;

/// Files that are open because somebody has used them not long ago.
#[pyfunction]
fn open_files() -> usize {
    files::count()
}

/// Forget what is known about a file, before and after it changes.
#[pyfunction]
fn forget_file(path: PathBuf) {
    files::forget(path);
}

/// Forget all files, and give the memory back that waits for the next array.
#[pyfunction]
fn forget_all_files() {
    files::clear();
    memory::clear();
}

/// Keep so many files open, and with them so many bytes of what is known about them.
#[pyfunction]
fn keep_files(files: usize, bytes: usize) {
    files::keep(files, bytes);
}

/// Give each of two files the name of the other one, in one step. It is an `OSError` where that is not possible.
#[pyfunction]
fn exchange_files(a: PathBuf, b: PathBuf) -> PyResult<()> {
    Ok(file::exchange(&a, &b)?)
}

/// The threads that one call can have now.
#[pyfunction]
fn threads() -> usize {
    pool::available()
}

/// The processors that this process may use.
#[pyfunction]
fn processors() -> usize {
    pool::processors()
}

/// Have so many threads, whatever the number of processors, or with 0 as many as there are. Call it before the first
/// read, because later it cannot add any.
#[pyfunction]
fn set_threads(threads: usize) {
    pool::set_size(threads);
}

/// Let no call have more threads than this, or with 0, as many as there are.
#[pyfunction]
fn set_thread_limit(threads: usize) {
    pool::set_limit(threads);
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    bolide_fits::python::register(module)?;
    module.add_function(wrap_pyfunction!(open_files, module)?)?;
    module.add_function(wrap_pyfunction!(forget_file, module)?)?;
    module.add_function(wrap_pyfunction!(forget_all_files, module)?)?;
    module.add_function(wrap_pyfunction!(keep_files, module)?)?;
    module.add_function(wrap_pyfunction!(exchange_files, module)?)?;
    module.add_function(wrap_pyfunction!(threads, module)?)?;
    module.add_function(wrap_pyfunction!(processors, module)?)?;
    module.add_function(wrap_pyfunction!(set_threads, module)?)?;
    module.add_function(wrap_pyfunction!(set_thread_limit, module)?)
}
