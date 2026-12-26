//! Numbers from lists of Python.

use bolide_base::python::Library;
use bolide_base::{Array, DType};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList};
use pyo3::wrap_pyfunction;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(numbers_of_list, module)?)
}

/// The numbers of a list, for `library`: floats, integers that have room in 64 bits, or truth values. It is None if the
/// list is empty, and if it has anything else or more than one kind of these.
#[pyfunction]
fn numbers_of_list<'py>(
    py: Python<'py>,
    list: &Bound<'py, PyList>,
    library: Library,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(first) = list.iter().next() else {
        return Ok(None);
    };
    let array = if first.is_exact_instance_of::<PyFloat>() {
        collect(list, DType::Float64, |item| {
            Some(item.cast_exact::<PyFloat>().ok()?.value().to_ne_bytes())
        })
    } else if first.is_exact_instance_of::<PyInt>() {
        collect(list, DType::Int64, |item| {
            Some(item.cast_exact::<PyInt>().ok()?.extract::<i64>().ok()?.to_ne_bytes())
        })
    } else {
        collect(list, DType::Bool, |item| {
            Some([u8::from(item.cast_exact::<PyBool>().ok()?.is_true())])
        })
    };
    array?.map(|array| array.into_python(py, library)).transpose()
}

fn collect<const N: usize>(
    list: &Bound<'_, PyList>,
    dtype: DType,
    read: impl Fn(&Bound<'_, PyAny>) -> Option<[u8; N]>,
) -> PyResult<Option<Array>> {
    let mut array = Array::new(dtype, &[list.len()])?;
    let room = array.bytes_mut().as_chunks_mut().0;
    if room.len() != list.len() {
        return Ok(None);
    }
    for (item, room) in list.iter().zip(room) {
        let Some(number) = read(&item) else { return Ok(None) };
        *room = number;
    }
    Ok(Some(array))
}
