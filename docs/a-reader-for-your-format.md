# A reader for your format

This page is for somebody who has files of another kind, and wants them in PyTorch, JAX or NumPy as quickly as FITS
files. The crate `bolide-base` has what any reader needs: files that stay open, threads, memory, arrays for each of
these libraries, and answers that never mix two versions of a file. You write what only you know: where the numbers are.

[`examples/npy_reader`](../examples/npy_reader/src/lib.rs) is a complete one for the `.npy` files of NumPy. You need
Rust 1.89 or later. In a copy of this repository:

    cd examples/npy_reader
    pip install .
    python try_it.py

```text
the same numbers: True
whole versions of a file that changes: True
```

To begin your own, copy this folder to a place outside of this repository, and replace `npy_reader` by another name in
both `.toml` files, in the last function of `src/lib.rs` and in `try_it.py`. Then replace what reads the header. The
rest of this page goes through it.

## 1. `Cargo.toml`

A module for Python is a `cdylib`, and stands on PyO3 and `bolide-base`:

```toml
[lib]
crate-type = ["cdylib"]
```

Outside of this repository, the crate comes from a commit of it, and not from a path:

```toml
bolide-base = { git = "https://github.com/astroai/bolide", rev = "…", features = ["python"] }
```

`pyproject.toml` has all that `pip install .` needs. With `abi3-py311`, one build works for every Python from 3.11 on.

## 2. Where the numbers are

`header_of` reads the first bytes, and says which type and shape the numbers have, and where they begin. Files come from
anywhere, so whatever is in them may lead to an error, but never to a panic, or to more memory than the file explains.
`file.read_range` looks at the size of the file before it asks for memory, and the next function does the same:

```rust
    if size.is_none_or(|size| size > file.size() - start) {
        return Err(damaged("it ends within its numbers"));
    }
```

## 3. Read them with all threads

```rust
    let mut array = Array::for_bytes_at(start, dtype, &shape)?;
    // The threads take one part after the other. No two of them write to the same bytes.
    let parts = array.bytes_mut().chunks_mut(PART).enumerate().collect();
    pool::run_each(parts, pool::available(), |(number, part)| {
        file.read_at(part, start + (number * PART) as u64)
    })?;
```

If your numbers are compressed, or in chunks, this is where the work is. `bolide-pack` unpacks DEFLATE and BZIP2,
`bolide-codecs` has zstd, Blosc and more of them, `recent` keeps chunks that are wanted again, and `slow` asks a disk or
a network for the next bytes in time. The type of an `Array` is one of the 15 of `DType`, in the order of bytes of this
machine.

## 4. One version of the file

Another program can write to the file at any moment. `check` leaves a note then, and `steady` does all of it again:

```rust
    steady(|| {
        // If somebody has read this file before, it is still open.
        let file = files::open(path)?;
        let made = numbers_of(&file);
        // This comes last, and also after an error, because half of a new file looks like a damaged one.
        file.check()?;
        made
    })
```

Open the file inside of the closure, because the next try needs its new version. Mind the `?`: if `numbers_of(&file)?`
returned at once, nobody would ask whether the file has changed, and the user would hear of a damaged file.

## 5. Hand them to Python

```rust
#[pyfunction]
#[pyo3(signature = (path, library=Library::NumPy))]
fn read(py: Python<'_>, path: PathBuf, library: Library) -> PyResult<Py<PyAny>> {
    // Other threads of Python run meanwhile.
    let array = py.detach(|| load(&path)).map_err(|error| match error {
        Error::Missing(_) | Error::Forbidden(_) => error, // These name the file already.
        error => error.at(path.display()),
    })?;
    Ok(array.into_python(py, library)?.unbind())
}
```

`into_python` copies nothing. It gives the memory of the array to the library that `library` names. An `Error` becomes
the exception of Python that fits, such as `OSError` for `Error::File`.

```rust
#[pymodule(gil_used = true)]
fn npy_reader(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?; // once for each module
    module.add_function(wrap_pyfunction!(read, module)?)
}
```

`gil_used = true` has to be there: the functions for tensors rely on it.

## 6. Test it

- Compare it with a slow and simple reader, on files with random numbers of each type.
- Damage files: cut them at each byte, and change some bytes. Each of them is an error or gives an answer, and none ends
  Python.
- Read a file that another thread changes all the time, as `try_it.py` does.
- Read in a child process that comes from a `fork`, as the workers of a `DataLoader` do. What is in a `static` needs
  `bolide_base::lock`, because a lock of the standard library can stay locked there for ever.

## What to decide

**What to keep.** `files::open` keeps the file open for the next call, together with what you have found out about it.
`file.known::<Facts>()` gives your own struct for this version of the file, for example with the places of all chunks.
It goes away when the file changes.

**Read or map.** `file.look()` shows the bytes of a file without a copy. It is quicker for many small parts, but these
bytes can change while you look at them.

**One module or several.** Crates that go into the same module have to name the same commit of bolide. Several modules
in one process do not disturb each other.

[The crates](crates.md) says more about files, threads, memory and loops, with what we have measured. [The README of
`bolide-base`](../crates/bolide-base/README.md) lists all of its parts, and torchhdf5, a reader for HDF5, is a large one
on the same crates.
