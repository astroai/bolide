//! What `tests/test_far.py` needs for files on servers and files that are open in Python.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::{Error, Result, Source, files};
use bolide_far::python::{Given, away};
use bolide_far::{Far, FarFile, Part, Store, Wanted};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// A file that is anywhere.
#[pyclass(frozen)]
struct File {
    source: Arc<dyn Source>,
    far: Option<Arc<FarFile>>,
    #[pyo3(get)]
    name: String,
    /// "path", "bytes" or "store".
    #[pyo3(get)]
    kind: &'static str,
}

fn as_ranges(ranges: Vec<(u64, u64)>) -> Vec<Range<u64>> {
    ranges.into_iter().map(|(start, end)| start..end).collect()
}

#[pymethods]
impl File {
    /// So many bytes of the beginning come together with the size.
    #[new]
    #[pyo3(signature = (source, first = 0))]
    fn new(source: &Bound<'_, PyAny>, first: u64) -> PyResult<File> {
        let given = Given::of(source)?;
        away(source.py(), || {
            Ok(match given {
                Given::Path(path) => File {
                    source: files::open(&path)?,
                    far: None,
                    name: path.display().to_string(),
                    kind: "path",
                },
                Given::Bytes(bytes) => File {
                    source: Arc::new(Bytes(bytes)),
                    far: None,
                    name: String::new(),
                    kind: "bytes",
                },
                Given::Store(store, name) => {
                    let far = Arc::new(FarFile::open_with(store, first).map_err(|error| error.at(&name))?);
                    File {
                        source: far.clone(),
                        far: Some(far),
                        name,
                        kind: "store",
                    }
                }
            })
        })
    }

    #[getter]
    fn size(&self) -> u64 {
        self.source.size()
    }

    /// Bytes from one place to another one.
    fn read<'py>(&self, py: Python<'py>, start: u64, end: u64) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = away(py, || self.source.read_range(start..end))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Say that these ranges are needed soon.
    fn begin(&self, py: Python<'_>, ranges: Vec<(u64, u64)>) -> PyResult<()> {
        away(py, || {
            self.source.begin(&as_ranges(ranges));
            Ok(())
        })
    }

    /// These ranges one after the other, but say before that all of them are needed.
    fn read_soon<'py>(&self, py: Python<'py>, ranges: Vec<(u64, u64)>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let found = away(py, || {
            let ranges = as_ranges(ranges);
            self.source.begin(&ranges);
            let read = |range| self.source.read_range(range);
            ranges.into_iter().map(read).collect::<Result<Vec<_>>>()
        })?;
        Ok(found.iter().map(|bytes| PyBytes::new(py, bytes)).collect())
    }

    /// All ranges at the same time.
    fn read_many<'py>(&self, py: Python<'py>, ranges: Vec<(u64, u64)>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let far = self
            .far
            .as_ref()
            .ok_or_else(|| Error::Argument("this is a file on a disk".into()))?;
        let found = away(py, || {
            let asked = far.ask(&as_ranges(ranges))?;
            asked.iter().map(|asked| asked.wait()).collect::<Result<Vec<_>>>()
        })?;
        let bytes = found
            .iter()
            .map(|piece| piece.as_ref().map_or(&[][..], |piece| piece.get()));
        Ok(bytes.map(|bytes| PyBytes::new(py, bytes)).collect())
    }
}

/// Files in a folder that is far away.
#[pyclass(frozen)]
struct Folder {
    far: Far,
    #[pyo3(get)]
    name: String,
}

#[pymethods]
impl Folder {
    #[new]
    fn new(source: &Bound<'_, PyAny>) -> PyResult<Folder> {
        match Given::of(source)? {
            Given::Store(store, name) => Ok(Folder {
                far: Far::new(store),
                name,
            }),
            _ => Err(Error::Argument("this folder is not far away".into()))?,
        }
    }

    /// Whole files, each of at most so many bytes, or None for those that are not there.
    fn read<'py>(&self, py: Python<'py>, paths: Vec<String>, most: u64) -> PyResult<Vec<Option<Bound<'py, PyBytes>>>> {
        let wanted = |path| Wanted {
            path,
            part: Part::Whole(most),
        };
        let found = away(py, || {
            let asked = self.far.ask(&paths.into_iter().map(wanted).collect::<Vec<_>>())?;
            asked.iter().map(|asked| asked.wait()).collect::<Result<Vec<_>>>()
        })?;
        Ok(found
            .iter()
            .map(|piece| piece.as_ref().map(|piece| PyBytes::new(py, piece.get())))
            .collect())
    }

    /// The last bytes of a file.
    fn last<'py>(&self, py: Python<'py>, path: String, count: u64) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let part = Part::Last(count);
        let found = away(py, || self.far.ask(&[Wanted { path, part }])?[0].wait())?;
        Ok(found.map(|piece| PyBytes::new(py, piece.get())))
    }

    /// Write whole files at the same time.
    fn put(&self, py: Python<'_>, files: Vec<(String, Vec<u8>)>) -> PyResult<()> {
        away(py, || {
            let written = self.far.put(files)?;
            // Each has an answer that somebody has to see, also behind one that has gone wrong.
            let done: Vec<_> = written.into_iter().map(|written| written.wait()).collect();
            done.into_iter().collect()
        })
    }

    fn delete(&self, py: Python<'_>, paths: Vec<String>) -> PyResult<()> {
        away(py, || self.far.delete(&paths))
    }

    fn sizes(&self, py: Python<'_>, paths: Vec<String>) -> PyResult<Vec<Option<u64>>> {
        away(py, || self.far.store().sizes(&paths))
    }

    fn folders(&self, py: Python<'_>, path: &str) -> PyResult<Vec<String>> {
        away(py, || self.far.store().folders(path))
    }
}

/// Where a path leads, as Rust sees it.
#[pyfunction]
fn path_of(source: &Bound<'_, PyAny>) -> PyResult<Option<PathBuf>> {
    Ok(match Given::of(source)? {
        Given::Path(path) => Some(path),
        _ => None,
    })
}

/// Ask for all bytes of a file, and let go of them at once.
#[pyfunction]
fn ask_and_leave(source: &Bound<'_, PyAny>) -> PyResult<()> {
    let Given::Store(store, _) = Given::of(source)? else {
        return Err(Error::Argument("this is not far away".into()))?;
    };
    away(source.py(), || {
        let size = store.size()?;
        FarFile::new(Far::new(store as Arc<dyn Store>), "", size)
            .ask(&[0..size])
            .map(drop)
    })
}

#[pymodule(gil_used = true)]
fn from_afar(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<File>()?;
    module.add_class::<Folder>()?;
    module.add_function(wrap_pyfunction!(path_of, module)?)?;
    module.add_function(wrap_pyfunction!(ask_and_leave, module)?)
}
