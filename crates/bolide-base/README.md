# bolide-base

What every reader of files needs, and nothing about any format of files:

- `Array`: numbers of 13 types in aligned memory. PyTorch, JAX and NumPy take them over without a copy.
- `python::View`: tensors of the caller, to read from and to write into, for example for `out=`.
- `pool`: one pool of threads for the whole process. It works after a `fork`.
- `File`, `Map` and `Bytes`: bytes from a file, from a mapped file or from memory behind one trait, `Source`, and the
  version of a file, which changes whenever somebody writes to it.
- `Error`: what goes wrong. In Python each kind is the built-in exception that fits.

The feature `python` turns on everything that needs Python. A crate for a format has the same feature, and a function
that adds what it has to a module:

```rust
#[cfg(feature = "python")]
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?; // once for each extension module
    module.add_function(wrap_pyfunction!(read, module)?)
}

#[pyfunction]
#[pyo3(signature = (path, library=Library::PyTorch))]
fn read(py: Python<'_>, path: PathBuf, library: Library) -> PyResult<Py<PyAny>> {
    let array = py.detach(|| {
        let file = File::open(&path)?;
        let mut array = Array::new(DType::Int16, &[file.size() as usize / 2])?;
        let parts = array.bytes_mut().chunks_mut(1 << 20).enumerate().collect();
        pool::run_each(parts, pool::available(), |(i, part)| file.read_at(part, (i as u64) << 20))?;
        Ok::<_, Error>(array)
    })?;
    Ok(array.into_python(py, library)?.unbind())
}
```

`examples/handoff.rs` is a small module like that, and `tests/test_base.py` tries it with each library.
