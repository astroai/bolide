//! What Python can read, as a [`Store`]: addresses of servers and everything else that fsspec knows, and files that are
//! open.
//!
//! ```no_run
//! use std::path::PathBuf;
//!
//! use bolide_base::{Error, Source};
//! use bolide_far::{FarFile, python};
//! use pyo3::prelude::*;
//!
//! /// The first bytes of a file on a disk, on a server, or in the memory of Python.
//! #[pyfunction]
//! fn head(source: &Bound<'_, PyAny>, count: usize) -> PyResult<Vec<u8>> {
//!     let given = python::Given::of(source)?;
//!     python::away(source.py(), || {
//!         let mut head = vec![0; count];
//!         match given {
//!             python::Given::Path(path) => bolide_base::files::open(path)?.read_at(&mut head, 0)?,
//!             python::Given::Bytes(bytes) => bolide_base::file::Bytes(bytes).read_at(&mut head, 0)?,
//!             python::Given::Store(store, name) => {
//!                 let read = FarFile::open(store).and_then(|file| file.read_at(&mut head, 0));
//!                 read.map_err(|error| error.at(name))?;
//!             }
//!         }
//!         Ok(head)
//!     })
//! }
//! ```

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::array::Shared;
use bolide_base::lock::{Lock, process};
use bolide_base::python::{View, known};
use bolide_base::{Error, Result, intern};
use pyo3::exceptions::{
    PyFileNotFoundError, PyKeyboardInterrupt, PyMemoryError, PyNotImplementedError, PyPermissionError,
};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString};

use crate::{Answer, Cache, Cached, Edition, News, Part, Store, Wanted};

/// What somebody in Python gives for a file or a folder.
pub enum Given {
    /// The path of a file that the system can open.
    Path(PathBuf),
    /// Bytes that are in memory: of `bytes`, a `memoryview`, or anything else with a buffer.
    Bytes(Shared),
    /// What only Python can read, and what to call it when something is wrong.
    Store(Arc<dyn Store>, String),
}

impl Given {
    /// A path, an address such as `s3://bucket/numbers`, something with a file system of fsspec in it, a file that is
    /// open for reading, or an object with bytes. Anything else is a `TypeError`.
    pub fn of(source: &Bound<'_, PyAny>) -> PyResult<Given> {
        let is_text = source.is_instance_of::<PyString>();
        if (is_text || source.hasattr("__fspath__")?)
            && let Ok(path) = source.extract::<PathBuf>()
            && !path.to_str().is_some_and(|path| path.contains("://"))
        {
            return Ok(Given::Path(path));
        }
        if !is_text && let Ok(view) = View::of(source) {
            view.bytes()?;
            return Ok(Given::Bytes(Arc::new(Kept(view))));
        }
        let find = names(source.py())?.get_item(intern!(source.py(), "find"))?;
        let find = find.ok_or_else(|| Error::Internal("far.py has lost a function".into()))?;
        let found = find.call1((source,))?;
        if let Ok(path) = found.extract::<PathBuf>() {
            return Ok(Given::Path(path));
        }
        let name = found.getattr("name")?.extract()?;
        let cache: Option<(PathBuf, u64, String)> = found.call_method0("cache")?.extract()?;
        let store = Arc::new(PyStore(found.unbind()));
        Ok(match cache {
            Some((folder, most, address)) => {
                Given::Store(Arc::new(Cached::new(store, known_cache(folder, most)?, address)), name)
            }
            None => Given::Store(store, name),
        })
    }
}

/// The cache that somebody has set up for this process.
fn known_cache(folder: PathBuf, most: u64) -> Result<Arc<Cache>> {
    static KNOWN: Lock<Option<Arc<Cache>>> = Lock::new(None);
    let mut known = KNOWN.lock();
    if let Some(cache) = known
        .as_ref()
        .filter(|cache| cache.folder() == folder && cache.most() == most)
    {
        return Ok(cache.clone());
    }
    Ok(known.insert(Arc::new(Cache::new(folder, most)?)).clone())
}

/// The bytes of an object of Python, for as long as it exists.
struct Kept(View);

impl AsRef<[u8]> for Kept {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes().unwrap_or(&[])
    }
}

/// The names in `far.py`. Each library that has this crate in it has its own, with a version of its own.
fn names(py: Python<'_>) -> PyResult<&Bound<'_, PyDict>> {
    static NAMES: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
    let run = || {
        let builtins = py.import(intern!(py, "builtins"))?;
        let code = (include_str!("far.py"), "bolide_far.py", "exec");
        let code = builtins.getattr(intern!(py, "compile"))?.call1(code)?;
        let names = PyDict::new(py);
        names.set_item(intern!(py, "__name__"), "bolide_far")?;
        builtins.getattr(intern!(py, "exec"))?.call1((code, &names))?;
        Ok::<_, PyErr>(names.unbind())
    };
    Ok(known(py, &NAMES, run)?.bind(py))
}

thread_local! {
    /// Somebody has pressed Ctrl-C while this thread waited. Errors of Rust cannot carry that.
    static INTERRUPT: RefCell<Option<PyErr>> = const { RefCell::new(None) };
}

/// After Ctrl-C, this thread asks for nothing any more and waits for nothing, until [`away`] ends. So it makes no
/// difference if a reader ignores an error, as it may if it only asks ahead of time.
fn go_on() -> Result<()> {
    match INTERRUPT.with_borrow(Option::is_some) {
        true => Err(Error::File("KeyboardInterrupt".into())),
        false => Ok(()),
    }
}

/// Do something without Python, while other threads of Python run. Whatever reads from a [`Given::Store`] has to be
/// done like that: if somebody presses Ctrl-C while it waits, the error is a `KeyboardInterrupt`.
pub fn away<T: Send>(py: Python<'_>, work: impl FnOnce() -> Result<T> + Send) -> PyResult<T> {
    INTERRUPT.take();
    let done = py.detach(work);
    match INTERRUPT.take() {
        Some(interrupt) => Err(interrupt),
        None => done.map_err(PyErr::from),
    }
}

/// Wait for a future.
fn result_of<'py>(future: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = future.py();
    let wait = names(py)?.as_any().get_item(intern!(py, "result_of"))?;
    wait.call1((future,))
}

/// An object of a class in `far.py`.
struct PyStore(Py<PyAny>);

/// What it answers: a future.
struct PyAnswer {
    future: Option<Py<PyAny>>,
    process: u32,
}

impl Store for PyStore {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        self.ask_if_new(wanted, &vec![None; wanted.len()])
    }

    fn ask_if_new(&self, wanted: &[Wanted], known: &[Option<Edition>]) -> Result<Vec<Box<dyn Answer>>> {
        go_on()?;
        let number = |n: u64| i64::try_from(n).unwrap_or(i64::MAX);
        let parts = wanted.iter().zip(known).map(|(wanted, known)| {
            let (start, end) = match wanted.part {
                // One byte more than there may be shows whether there are more.
                Part::Whole(most) => (None, Some(number(most.saturating_add(1)))),
                Part::Last(count) => (Some(-number(count)), None),
                Part::Between(start, end) => (Some(number(start)), Some(number(end))),
            };
            let tag = known.as_ref().and_then(|known| known.tag.as_deref());
            (&*wanted.path, start, end, tag)
        });
        let parts: Vec<_> = parts.collect();
        Python::attach(|py| {
            let futures = self.0.bind(py).call_method1(intern!(py, "ask"), (parts,));
            futures.and_then(answers).map_err(|error| explained(py, error))
        })
    }

    fn size(&self) -> Result<u64> {
        self.size_with_edition().map(|(size, _)| size)
    }

    fn size_with_edition(&self) -> Result<(u64, Edition)> {
        go_on()?;
        Python::attach(|py| {
            let size = self.0.bind(py).call_method0(intern!(py, "size"));
            let size = size.map_err(|error| explained(py, error))?;
            if let Ok((size, edition)) = size.extract() {
                return Ok((size, edition_of(edition)));
            }
            let size: Option<u64> = size.extract().map_err(|error| explained(py, error))?;
            let size = size.ok_or_else(|| Error::File("the server does not say how long this file is".into()))?;
            Ok((size, Edition::default()))
        })
    }

    fn folders(&self, path: &str) -> Result<Vec<String>> {
        go_on()?;
        Python::attach(|py| {
            let names = self.0.bind(py).call_method1(intern!(py, "folders"), (path,));
            names
                .and_then(|names| names.extract())
                .map_err(|error| explained(py, error))
        })
    }

    fn sizes(&self, paths: &[String]) -> Result<Vec<Option<u64>>> {
        go_on()?;
        Python::attach(|py| {
            let sizes = self.0.bind(py).call_method1(intern!(py, "sizes"), (paths,));
            sizes
                .and_then(|sizes| sizes.extract())
                .map_err(|error| explained(py, error))
        })
    }

    fn put(&self, files: Vec<(String, Vec<u8>)>) -> Result<Vec<Box<dyn Answer>>> {
        go_on()?;
        Python::attach(|py| {
            let files = files.into_iter().map(|(path, bytes)| (path, PyBytes::new(py, &bytes)));
            let files: Vec<_> = files.collect();
            let futures = self.0.bind(py).call_method1(intern!(py, "put"), (files,));
            futures.and_then(answers).map_err(|error| explained(py, error))
        })
    }

    fn delete(&self, paths: &[String]) -> Result<()> {
        go_on()?;
        Python::attach(|py| {
            let done = self.0.bind(py).call_method1(intern!(py, "delete"), (paths,));
            done.map(drop).map_err(|error| explained(py, error))
        })
    }
}

/// One for each future.
fn answers(futures: Bound<'_, PyAny>) -> PyResult<Vec<Box<dyn Answer>>> {
    let answer = |future: PyResult<Bound<'_, PyAny>>| {
        let answer = PyAnswer {
            future: Some(future?.unbind()),
            process: process(),
        };
        Ok(Box::new(answer) as Box<dyn Answer>)
    };
    futures.try_iter()?.map(answer).collect()
}

/// What `far.py` knows about a version: the size of all of the file, its tag, and the time of its last change.
type PyEdition = (Option<u64>, Option<String>, Option<String>);

fn edition_of((size, tag, time): PyEdition) -> Edition {
    Edition { size, tag, time }
}

impl Answer for PyAnswer {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        Ok(self.wait_with_edition()?.map(|(bytes, _)| bytes))
    }

    fn wait_with_edition(self: Box<Self>) -> Result<Option<(Shared, Edition)>> {
        match self.news()? {
            News::Same => Err(Error::Internal(
                "somebody wants bytes, and nobody has asked for them".into(),
            )),
            News::Gone => Ok(None),
            News::Bytes(bytes, edition) => Ok(Some((bytes, edition))),
        }
    }

    fn news(mut self: Box<Self>) -> Result<News> {
        go_on()?;
        let Some(future) = self.future.take() else {
            return Err(Error::Internal("nobody has asked for this".into()));
        };
        Python::attach(|py| {
            let answer = result_of(future.bind(py)).map_err(|error| explained(py, error))?;
            if answer.is_none() {
                return Ok(News::Gone);
            }
            if answer.is_instance_of::<PyBool>() {
                return Ok(News::Same);
            }
            if let Ok((bytes, edition)) = answer.extract::<(PyBackedBytes, PyEdition)>() {
                return Ok(News::Bytes(Arc::new(bytes), edition_of(edition)));
            }
            if let Ok(bytes) = answer.extract::<PyBackedBytes>() {
                return Ok(News::Bytes(Arc::new(bytes), Edition::default()));
            }
            let view = View::of(&answer).map_err(|error| explained(py, error))?;
            view.bytes()?;
            Ok(News::Bytes(Arc::new(Kept(view)), Edition::default()))
        })
    }
}

impl Drop for PyAnswer {
    /// Nobody needs the answer any more, so it does not have to come. A child process leaves the questions of its
    /// parent alone, because another thread may have had their locks during the fork.
    fn drop(&mut self) {
        if let Some(future) = self.future.take()
            && self.process == process()
        {
            Python::try_attach(|py| drop(future.bind(py).call_method0(intern!(py, "cancel"))));
        }
    }
}

/// What Python says is wrong, with the name of the error, because the text alone may say little.
fn explained(py: Python<'_>, mut error: PyErr) -> Error {
    // If somebody presses Ctrl-C while Python takes a lock, it can fail to give the lock back, and says only that.
    if let Ok(first) = error.value(py).getattr(intern!(py, "__context__"))
        && first.is_instance_of::<PyKeyboardInterrupt>()
    {
        error = PyErr::from_value(first);
    }
    let text = match error.get_type(py).name() {
        Ok(name) => format!("{name}: {}", error.value(py)),
        Err(_) => error.to_string(),
    };
    if error.is_instance_of::<PyKeyboardInterrupt>(py) {
        INTERRUPT.set(Some(error));
        return Error::File(text);
    }
    match error {
        _ if error.is_instance_of::<PyFileNotFoundError>(py) => Error::Missing(text),
        _ if error.is_instance_of::<PyPermissionError>(py) => Error::Forbidden(text),
        _ if error.is_instance_of::<PyMemoryError>(py) => Error::Memory(text),
        _ if error.is_instance_of::<PyNotImplementedError>(py) => Error::Unsupported(text),
        _ => Error::File(text),
    }
}
