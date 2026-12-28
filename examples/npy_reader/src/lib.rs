//! A module for Python that reads `.npy` files, as an example of a reader on the crates of bolide.
//!
//! The format is a line of text that says what the numbers are, and then the numbers. Everything else is what any
//! reader needs. `bolide-base` has files that stay open, threads, an answer from a single version of the file, and
//! arrays for PyTorch, JAX and NumPy. `bolide-far` has files on servers, and those that are open in Python.

use std::ops::Range;
use std::path::Path;

use bolide_base::file::Bytes;
use bolide_base::python::Library;
use bolide_base::slow::Soon;
use bolide_base::steady::steady;
use bolide_base::{Array, DType, Error, Result, Source, files, pool};
use bolide_far::FarFile;
use bolide_far::python::{Given, away};
use pyo3::prelude::*;

/// A thread reads so many bytes at a time.
const PART: usize = 1 << 20;

/// What the header says.
struct Header {
    dtype: DType,
    shape: Vec<usize>,
    /// The first byte of the numbers.
    start: u64,
}

/// Whatever is in a file, it may lead to an error, and never to a panic, or to more memory than the file explains.
fn damaged(what: &str) -> Error {
    Error::File(format!("the file is damaged: {what}"))
}

fn header_of(file: &dyn Source) -> Result<Header> {
    let read = |range: Range<u64>| {
        // This looks at the size of the file before it asks for memory.
        file.read_range(range).map_err(|_| damaged("it ends within its header"))
    };
    let first = read(0..12)?;
    if !first.starts_with(b"\x93NUMPY") {
        return Err(Error::File("this is no .npy file".into()));
    }
    let (at, size) = match first[6] {
        1 => (10, u32::from_le_bytes([first[8], first[9], 0, 0])),
        _ => (12, u32::from_le_bytes([first[8], first[9], first[10], first[11]])),
    };
    let start = at + u64::from(size);
    // For example {'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }
    let text = String::from_utf8(read(at..start)?).map_err(|_| damaged("its header is no text"))?;
    let after = |name: &str| {
        let rest = text
            .split_once(&format!("'{name}':"))
            .map(|(_, rest)| rest.trim_start());
        rest.ok_or_else(|| damaged(&format!("its header has no {name}")))
    };
    let descr = after("descr")?;
    let dtype = match descr.split('\'').nth(1) {
        Some("|u1") => DType::UInt8,
        Some("|i1") => DType::Int8,
        Some("<i2") => DType::Int16,
        Some("<u2") => DType::UInt16,
        Some("<i4") => DType::Int32,
        Some("<i8") => DType::Int64,
        Some("<f4") => DType::Float32,
        Some("<f8") => DType::Float64,
        _ => {
            let kind: String = descr.chars().take(20).collect();
            return Err(Error::Unsupported(format!("this reader does not know the type {kind}")));
        }
    };
    if after("fortran_order")?.starts_with("True") {
        return Err(Error::Unsupported(
            "this reader does not know the order of Fortran".into(),
        ));
    }
    let sides = after("shape")?.strip_prefix('(').and_then(|rest| rest.split_once(')'));
    let (sides, _) = sides.ok_or_else(|| damaged("its shape is not complete"))?;
    let sides = sides.split(',').map(str::trim).filter(|side| !side.is_empty());
    let shape = sides
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| damaged("its shape has no numbers"))?;
    Ok(Header { dtype, shape, start })
}

fn numbers_of(file: &dyn Source) -> Result<Array> {
    let Header { dtype, shape, start } = header_of(file)?;
    let size = shape
        .iter()
        .try_fold(dtype.size() as u64, |size, &side| size.checked_mul(side as u64));
    let size = size.filter(|size| *size <= file.size() - start);
    let size = size.ok_or_else(|| damaged("it ends within its numbers"))?;
    let mut array = Array::for_bytes_at(start, dtype, &shape)?;
    let parts: Vec<_> = array.bytes_mut().chunks_mut(PART).enumerate().collect();
    let place = |number: usize| start + (number * PART) as u64;
    // Where every read is a wait, the next parts are on their way before somebody needs them.
    let ranges =
        |number: usize, each: &mut dyn FnMut(Range<u64>)| each(place(number)..place(number + 1).min(start + size));
    let soon = Soon::of_copies(file, parts.len(), size, &ranges);
    // The threads take one part after the other. No two of them write to the same bytes.
    pool::run_each(parts, pool::available(), |(number, part)| {
        soon.ask(number);
        file.read_at(part, place(number))
    })?;
    Ok(array)
}

fn load(path: &Path) -> Result<Array> {
    // Another program can write to the file at any moment. Then `check` tells `steady`, which does all of this again.
    steady(|| {
        // If somebody has read this file before, it is still open.
        let file = files::open(path)?;
        let made = numbers_of(&*file);
        // This comes last, and also after an error, because half of a new file looks like a damaged one.
        file.check()?;
        made
    })
}

/// Read a whole file: a path, an address such as `https://…` or `s3://…`, a file that is open in Python, or bytes.
/// `library` is "numpy", "torch" or "jax".
#[pyfunction]
#[pyo3(signature = (source, library=Library::NumPy))]
fn read(source: &Bound<'_, PyAny>, library: Library) -> PyResult<Py<PyAny>> {
    let py = source.py();
    let given = Given::of(source)?;
    // Other threads of Python run meanwhile, and Ctrl-C ends the wait for a server.
    let array = away(py, || match given {
        Given::Path(path) => load(&path).map_err(|error| match error {
            Error::Missing(_) | Error::Forbidden(_) => error, // These name the file already.
            error => error.at(path.display()),
        }),
        Given::Bytes(bytes) => numbers_of(&Bytes(bytes)),
        Given::Store(store, name) => FarFile::open(store)
            .and_then(|file| numbers_of(&file))
            .map_err(|error| error.at(name)),
    })?;
    Ok(array.into_python(py, library)?.unbind())
}

/// The functions for tensors look at memory of Python, and rely on `gil_used`: no other code of Python runs meanwhile.
#[pymodule(gil_used = true)]
fn npy_reader(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?; // once for each module
    module.add_function(wrap_pyfunction!(read, module)?)
}
