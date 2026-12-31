//! What `tests/test_base.py` needs to try the hand-off of arrays from Python.

use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::python::index::{self, Pick, Selection, Span};
use bolide_base::python::{Goal, Library, View, join};
use bolide_base::{Array, DType, Error, Source, files, pool};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::PyList;

fn dtype_of(name: &str) -> PyResult<DType> {
    Ok(DType::named(name).ok_or_else(|| Error::Argument(format!("there is no type {name}")))?)
}

/// An array whose bytes count up from 0, or are 0 and 1.
#[pyfunction]
#[pyo3(signature = (shape, dtype, library=Library::Nobody, read_only=false))]
fn counted(py: Python<'_>, shape: Vec<usize>, dtype: &str, library: Library, read_only: bool) -> PyResult<Py<PyAny>> {
    let dtype = dtype_of(dtype)?;
    let mut array = Array::new(dtype, &shape)?;
    let most = if dtype == DType::Bool { 1 } else { 255 };
    py.detach(|| (array.bytes_mut().iter_mut().enumerate()).for_each(|(i, byte)| *byte = i as u8 & most));
    let array = if read_only { array.read_only() } else { array };
    Ok(array.into_python(py, library)?.unbind())
}

/// The same bytes as they are in memory that belongs to somebody else.
#[pyfunction]
fn borrowed(py: Python<'_>, bytes: Vec<u8>, at: usize, dtype: &str, library: Library) -> PyResult<Py<PyAny>> {
    let dtype = dtype_of(dtype)?;
    let n = (bytes.len() - at) / dtype.size();
    Ok(Array::shared(Arc::new(bytes), at, dtype, &[n])?
        .into_python(py, library)?
        .unbind())
}

/// What we see of a tensor: type, shape, whether the bytes are swapped, and the bytes in C order. It can be anywhere if
/// we may make a copy.
#[pyfunction]
#[pyo3(signature = (tensor, fetch=false))]
fn seen(tensor: &Bound<'_, PyAny>, fetch: bool) -> PyResult<(&'static str, Vec<usize>, bool, Vec<u8>)> {
    let view = if fetch { View::fetch(tensor) } else { View::of(tensor) }?;
    let mut bytes = vec![0; view.shape().iter().product::<usize>() * view.dtype().size()];
    view.copy_to(&mut bytes);
    Ok((view.dtype().name(), view.shape().to_vec(), view.is_swapped(), bytes))
}

/// Many tensors as one, and where each of them begins.
#[pyfunction]
fn joined<'py>(tensors: &Bound<'py, PyList>, library: Library) -> PyResult<Option<[Bound<'py, PyAny>; 2]>> {
    let Some((values, starts)) = join(tensors)? else {
        return Ok(None);
    };
    let py = tensors.py();
    Ok(Some([
        values.into_python(py, library)?,
        starts.into_python(py, library)?,
    ]))
}

type Device<'py> = Option<Bound<'py, PyAny>>;

/// An array for each shape, whose bytes count up from 0, on this device.
#[pyfunction]
fn delivered<'py>(
    py: Python<'py>,
    shapes: Vec<Vec<usize>>,
    dtype: &str,
    library: Library,
    device: Device<'py>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let (goal, dtype) = (Goal::new(library, device)?, dtype_of(dtype)?);
    let mut delivery = goal.begin(py);
    let give = |shape: &Vec<usize>| {
        let mut array = Array::new(dtype, shape)?;
        (array.bytes_mut().iter_mut().enumerate()).for_each(|(i, byte)| *byte = i as u8);
        delivery.give(array)
    };
    let made = shapes.iter().map(give).collect::<PyResult<_>>()?;
    delivery.finish()?;
    Ok(made)
}

/// The names of a goal, and of what it is if somebody wants something else once.
#[pyfunction]
#[pyo3(signature = (library, device, other=None, there=None))]
fn names(
    py: Python<'_>,
    library: Library,
    device: Device<'_>,
    other: Option<Library>,
    there: Device<'_>,
) -> PyResult<(Option<&'static str>, Option<String>)> {
    Goal::new(library, device)?.or(other, there)?.names(py)
}

#[pyfunction]
fn check(py: Python<'_>, dtype: &str, library: Library, device: Device<'_>) -> PyResult<()> {
    Goal::new(library, device)?.check(py, dtype_of(dtype)?)
}

fn plain(span: &Span) -> (u64, usize, u64) {
    (span.start, span.count, span.step)
}

/// What an index says of each axis: a number, a list, or the three numbers of a slice.
#[pyfunction]
fn picks<'py>(key: &Bound<'py, PyAny>, lens: Vec<u64>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let py = key.py();
    let picks = index::picks(key, &lens)?;
    let pick = |pick| match pick {
        Pick::Number(place) => place.into_bound_py_any(py),
        Pick::Span(span) => plain(&span).into_bound_py_any(py),
        Pick::List(places) => places.into_bound_py_any(py),
    };
    picks.into_iter().map(pick).collect()
}

type Boxes = (Vec<Vec<(u64, usize, u64)>>, Vec<usize>);

fn boxes(selection: Selection) -> Boxes {
    let boxes = selection.boxes.iter().map(|spans| spans.iter().map(plain).collect());
    (boxes.collect(), selection.shape)
}

#[pyfunction]
fn select(key: &Bound<'_, PyAny>, lens: Vec<u64>) -> PyResult<Boxes> {
    Ok(boxes(Selection::of(key, &lens)?))
}

#[pyfunction]
fn crops(starts: &Bound<'_, PyAny>, size: Vec<usize>, lens: Vec<u64>) -> PyResult<Boxes> {
    Ok(boxes(Selection::crops(starts, &size, &lens)?))
}

/// Write 1, 2, 3 and so on into a tensor of float32.
#[pyfunction]
#[pyo3(signature = (tensor, fetch=false))]
fn count_into(tensor: &Bound<'_, PyAny>, fetch: bool) -> PyResult<()> {
    let mut view = if fetch { View::fetch(tensor) } else { View::of(tensor) }?;
    let numbers = view.numbers_mut::<f32>()?;
    (numbers.iter_mut().zip(1u16..)).for_each(|(number, i)| *number = i.into());
    Ok(())
}

/// The function of the README.
#[pyfunction]
#[pyo3(signature = (path, library=Library::PyTorch))]
fn read(py: Python<'_>, path: PathBuf, library: Library) -> PyResult<Py<PyAny>> {
    let array = py.detach(|| {
        let file = files::open(&path)?;
        let mut array = Array::new(DType::Int16, &[file.size() as usize / 2])?;
        let parts = array.bytes_mut().chunks_mut(1 << 20).enumerate().collect();
        pool::run_each(parts, pool::available(), |(i, part)| {
            file.read_at(part, (i as u64) << 20)
        })?;
        Ok::<_, Error>(array)
    })?;
    Ok(array.into_python(py, library)?.unbind())
}

/// How many threads have worked, and the threads of the pool.
#[pyfunction]
fn use_pool(py: Python<'_>, n: usize, threads: usize) -> (usize, usize) {
    let seen = std::sync::Mutex::new(std::collections::HashSet::new());
    py.detach(|| {
        pool::run(n, threads, |_| {
            std::thread::sleep(std::time::Duration::from_micros(200));
            seen.lock().unwrap().insert(std::thread::current().id());
        });
    });
    (seen.into_inner().unwrap().len(), pool::size())
}

/// Open a file so many times, and say how many files are open.
#[pyfunction]
fn open_again(py: Python<'_>, path: PathBuf, times: usize) -> PyResult<usize> {
    py.detach(|| (0..times).try_for_each(|_| files::open(&path).map(drop)))?;
    Ok(files::count())
}

#[pyfunction]
fn processors() -> usize {
    pool::processors()
}

#[pyfunction]
fn set_pool(size: usize) {
    pool::set_size(size);
}

#[pyfunction]
fn fail(kind: &str) -> PyResult<()> {
    let text = "why".to_owned();
    Err(match kind {
        "argument" => Error::Argument(text),
        "file" => Error::File(text),
        "missing" => Error::Missing(text),
        "unsupported" => Error::Unsupported(text),
        "memory" => Error::Memory(text),
        _ => Error::Internal(text),
    })?
}

// The functions of `bolide-base` for tensors rely on this, as its README says.
#[pymodule(gil_used = true)]
fn handoff(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_function(wrap_pyfunction!(counted, module)?)?;
    module.add_function(wrap_pyfunction!(borrowed, module)?)?;
    module.add_function(wrap_pyfunction!(seen, module)?)?;
    module.add_function(wrap_pyfunction!(joined, module)?)?;
    module.add_function(wrap_pyfunction!(delivered, module)?)?;
    module.add_function(wrap_pyfunction!(names, module)?)?;
    module.add_function(wrap_pyfunction!(check, module)?)?;
    module.add_function(wrap_pyfunction!(picks, module)?)?;
    module.add_function(wrap_pyfunction!(select, module)?)?;
    module.add_function(wrap_pyfunction!(crops, module)?)?;
    module.add_function(wrap_pyfunction!(count_into, module)?)?;
    module.add_function(wrap_pyfunction!(read, module)?)?;
    module.add_function(wrap_pyfunction!(use_pool, module)?)?;
    module.add_function(wrap_pyfunction!(open_again, module)?)?;
    module.add_function(wrap_pyfunction!(processors, module)?)?;
    module.add_function(wrap_pyfunction!(set_pool, module)?)?;
    module.add_function(wrap_pyfunction!(fail, module)?)
}
