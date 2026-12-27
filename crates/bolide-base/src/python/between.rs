//! Batches that go from a worker process to the main one, in [memory that comes back](crate::between).
//!
//! PyTorch sends each tensor in new shared memory, and through a connection of its own. Here the tensors of a batch that
//! [`shared_room`] has made stay where they are, and all others go together into one more block. What is left for the queue
//! is a message of some hundred bytes.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use pyo3::{intern, wrap_pyfunction};

#[cfg(target_os = "linux")]
use parcel::{pack, unpack};

/// Batches in batches in batches: what is deeper than this goes as it is.
const DEEPEST: usize = 16;

/// The function that makes the batch again, as the module of this library has it.
static ARRIVE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Adds the functions for the workers of loaders to a module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(shared_room, module)?)?;
    module.add_function(wrap_pyfunction!(leaving, module)?)?;
    module.add_function(wrap_pyfunction!(arrive, module)?)?;
    let _ = ARRIVE.set(module.py(), module.getattr("arrive")?.unbind());
    Ok(())
}

/// A tensor of PyTorch that another process can have later without a copy. What is in it can be anything. It is None as
/// long as this process has not sent a batch that has arrived somewhere (see [`leaving`]), where the system has no such
/// memory, and for types that we do not know.
#[pyfunction]
fn shared_room<'py>(py: Python<'py>, shape: Vec<usize>, dtype: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    #[cfg(target_os = "linux")]
    return parcel::room(py, &shape, dtype);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (py, shape, dtype);
        Ok(None)
    }
}

/// A batch of dicts, lists, tuples and tensors on its way to another process. It is only there to be pickled, once, and
/// what the other process gets is the batch itself, or what `make` makes of its parts.
#[pyfunction]
#[pyo3(signature = (batch, make=None))]
fn leaving(batch: Py<PyAny>, make: Option<Py<PyAny>>) -> Leaving {
    Leaving { batch, make }
}

#[pyclass(frozen, module = "bolide")]
struct Leaving {
    batch: Py<PyAny>,
    make: Option<Py<PyAny>>,
}

#[pymethods]
impl Leaving {
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let batch = self.batch.bind(py);
        #[cfg(target_os = "linux")]
        let (message, batch) = pack(batch)?;
        #[cfg(not(target_os = "linux"))]
        let (message, batch) = (Vec::new(), batch.clone());
        let arrive = ARRIVE.get(py).map(|arrive| arrive.bind(py).clone());
        let make = self.make.as_ref().map(|make| make.bind(py).clone());
        (arrive, (PyBytes::new(py, &message), batch, make)).into_pyobject(py)
    }
}

/// What [`Leaving`] becomes in the other process.
#[pyfunction]
fn arrive<'py>(
    message: &[u8],
    batch: Bound<'py, PyAny>,
    make: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    #[cfg(target_os = "linux")]
    let batch = unpack(message, batch)?;
    #[cfg(not(target_os = "linux"))]
    let _ = message;
    match make {
        Some(make) => make.call1(batch.cast_into::<PyTuple>()?),
        None => Ok(batch),
    }
}

/// The same batch, with something else in place of everything that is neither a dict nor a list or a tuple. These come in the
/// same order each time.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn map<'py>(
    object: Bound<'py, PyAny>,
    depth: usize,
    each: &mut impl FnMut(Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = object.py();
    if depth == DEEPEST {
        return each(object);
    }
    if let Ok(dict) = object.cast_exact::<PyDict>() {
        let made = PyDict::new(py);
        for (key, value) in dict {
            made.set_item(key, map(value, depth + 1, each)?)?;
        }
        return Ok(made.into_any());
    }
    if let Ok(list) = object.cast_exact::<PyList>() {
        let made = PyList::empty(py);
        for value in list {
            made.append(map(value, depth + 1, each)?)?;
        }
        return Ok(made.into_any());
    }
    // One with names is made from its parts, and any other class can have more in it than these.
    let is_exact = object.cast_exact::<PyTuple>().is_ok();
    match object.cast::<PyTuple>() {
        Ok(tuple) if is_exact || object.hasattr(intern!(py, "_fields"))? => {
            let parts = tuple.iter().map(|value| map(value, depth + 1, each));
            let parts = PyTuple::new(py, parts.collect::<PyResult<Vec<_>>>()?)?;
            if is_exact {
                Ok(parts.into_any())
            } else {
                object.get_type().call1(parts)
            }
        }
        _ => each(object),
    }
}

#[cfg(target_os = "linux")]
mod parcel {
    use std::sync::Arc;

    use super::super::stack::{Looks, class_of_pytorch, has_history, shape_of, sides, strides_of};
    use super::super::view;
    use super::super::{Array, DType, Library};
    use super::*;
    use crate::Error;
    use crate::array::{ALIGNED, bytes_for};
    use crate::between::{self, Block, Token};

    /// From so many bytes on, other Python code can run while they are copied.
    const LARGE: usize = 1 << 20;
    /// A message begins with the number of its blocks, or with this one if it is a question.
    const KNOCK: u64 = u64::MAX;

    pub fn room<'py>(py: Python<'py>, shape: &[usize], dtype: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(dtype) = DType::named(dtype) else {
            return Ok(None);
        };
        let size = bytes_for(dtype, shape)?;
        let Some(block) = (size > 0).then(|| between::room(size)).flatten() else {
            return Ok(None);
        };
        let numbers = block.numbers();
        // SAFETY: the block is for whoever has asked for it, and stays as long as the tensor.
        let array = unsafe { Array::between(block, numbers, 0, dtype, shape) }?;
        array.into_python(py, Library::PyTorch).map(Some)
    }

    /// A tensor that goes in a block.
    struct Piece<'py> {
        /// Which one it is of all that [`map`] finds.
        number: usize,
        _tensor: Bound<'py, PyAny>,
        start: *const u8,
        dtype: DType,
        shape: Vec<usize>,
        /// Bytes from one number to the next along each axis, if there are gaps.
        strides: Option<Vec<isize>>,
        /// The block that it is in, and where.
        place: Option<(usize, usize)>,
    }

    impl Piece<'_> {
        fn size(&self) -> usize {
            self.shape.iter().product::<usize>() * self.dtype.size()
        }
    }

    /// A message with all tensors that can go in blocks, and the batch without them.
    pub fn pack<'py>(batch: &Bound<'py, PyAny>) -> PyResult<(Vec<u8>, Bound<'py, PyAny>)> {
        let py = batch.py();
        if !between::is_answered() {
            // Then these go as PyTorch sends them, and a question with them.
            let knock = between::knock().map(|token| (KNOCK, <[u64; 5]>::from(token)));
            let message = knock.map_or(Vec::new(), |(knock, token)| bytes([knock].into_iter().chain(token)));
            return Ok((message, batch.clone()));
        }
        // Nobody has a tensor of a library that is not there.
        let has_pytorch = py.import("sys")?.getattr("modules")?.contains("torch")?;
        let looks = if has_pytorch {
            Looks::of(class_of_pytorch(py)?)?
        } else {
            None
        };
        let (mut pieces, mut number) = (Vec::new(), 0);
        map(batch.clone(), 0, &mut |object| {
            number += 1;
            if let Some(looks) = &looks
                && let Some((found, dtype)) = looks.at(&object)?
                && !has_history(&object)?
            {
                let (shape, strides) = (sides(shape_of(&found)), strides_of(&found, dtype));
                let has_gaps = !strides.is_empty() && !view::has_no_gaps(&shape, &strides, dtype.size());
                pieces.push(Piece {
                    number: number - 1,
                    _tensor: object.clone(),
                    start: found.start(),
                    dtype,
                    shape,
                    strides: has_gaps.then_some(strides),
                    place: None,
                });
            }
            Ok(object)
        })?;
        let mut blocks: Vec<Arc<Block>> = Vec::new();
        for piece in pieces
            .iter_mut()
            .filter(|piece| piece.strides.is_none() && piece.size() > 0)
        {
            if let Some((block, at)) = between::find(piece.start, piece.size()) {
                let known = blocks.iter().position(|other| Arc::ptr_eq(other, &block));
                let known = known.unwrap_or_else(|| {
                    blocks.push(block);
                    blocks.len() - 1
                });
                piece.place = Some((known, at));
            }
        }
        if let Some(block) = gather(py, &mut pieces, blocks.len())? {
            blocks.push(block);
        }
        pieces.retain(|piece| piece.place.is_some());
        let mut message = vec![blocks.len() as u64];
        for block in &blocks {
            message.extend(<[u64; 5]>::from(block.send()));
        }
        for piece in &pieces {
            let (block, at) = piece.place.expect("only these are left");
            let dtype = DType::ALL.iter().position(|&dtype| dtype == piece.dtype);
            let dtype = dtype.expect("all types are in this list");
            message.extend([piece.number, block, at, dtype, piece.shape.len()].map(|number| number as u64));
            message.extend(piece.shape.iter().map(|&side| side as u64));
        }
        let (mut number, mut left) = (0, pieces.iter().peekable());
        let batch = map(batch.clone(), 0, &mut |object| {
            number += 1;
            Ok(match left.next_if(|piece| piece.number == number - 1) {
                Some(_) => py.None().into_bound(py),
                None => object,
            })
        })?;
        Ok((bytes(message), batch))
    }

    /// Copy all tensors that are in no block into one more, which has this number.
    fn gather(py: Python<'_>, pieces: &mut [Piece<'_>], number: usize) -> PyResult<Option<Arc<Block>>> {
        let mut size = 0;
        for piece in pieces.iter().filter(|piece| piece.place.is_none()) {
            size = usize::next_multiple_of(size, ALIGNED) + piece.size();
        }
        let is_wanted = pieces.iter().any(|piece| piece.place.is_none());
        let Some(block) = is_wanted.then(|| between::room(size)).flatten() else {
            return Ok(None);
        };
        // SAFETY: nobody else has the block, and `room` gives at least so many bytes.
        let mut rest = unsafe { &mut *block.numbers().as_ptr() };
        let mut at = 0_usize;
        let mut copies = Vec::new();
        for piece in pieces.iter_mut().filter(|piece| piece.place.is_none()) {
            let skip = at.next_multiple_of(ALIGNED) - at;
            let (out, more) = rest[skip..].split_at_mut(piece.size());
            piece.place = Some((number, at + skip));
            (at, rest) = (at + skip + out.len(), more);
            copies.push((
                From(piece.start),
                &piece.shape[..],
                piece.strides.as_deref(),
                piece.dtype.size(),
                out,
            ));
        }
        let copy = move || {
            for (from, shape, strides, size, out) in copies.into_iter().filter(|copy| !copy.4.is_empty()) {
                // SAFETY: PyTorch says that these numbers are there, and each piece holds on to its tensor.
                unsafe {
                    match strides {
                        Some(strides) => view::collect({ from }.0, shape, strides, size, 0, out),
                        None => out.copy_from_slice(std::slice::from_raw_parts({ from }.0, out.len())),
                    }
                }
            }
        };
        if size < LARGE {
            copy()
        } else {
            py.detach(copy)
        }
        Ok(Some(block))
    }

    /// Where the numbers of a tensor are, for a thread without Python.
    #[derive(Clone, Copy)]
    struct From(*const u8);

    // SAFETY: this is only an address.
    unsafe impl Send for From {}

    fn bytes(message: impl IntoIterator<Item = u64>) -> Vec<u8> {
        message.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    /// The batch again, with the tensors of the message.
    pub fn unpack<'py>(message: &[u8], batch: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = batch.py();
        let (words, _) = message.as_chunks::<8>();
        let words: Vec<_> = words.iter().map(|&word| u64::from_le_bytes(word)).collect();
        let Some((&blocks, mut rest)) = words.split_first() else {
            return Ok(batch);
        };
        let is_wrong = || PyErr::from(Error::Internal("this message of another process is damaged".into()));
        if blocks == KNOCK {
            let (token, _) = rest.split_first_chunk::<5>().ok_or_else(is_wrong)?;
            // If it cannot be opened, nobody hears of it, and everything goes on as PyTorch does it.
            drop(Token::from(*token).open());
            return Ok(batch);
        }
        let mut loans = Vec::new();
        for _ in 0..blocks {
            let (token, more) = rest.split_first_chunk::<5>().ok_or_else(is_wrong)?;
            loans.push(Arc::new(Token::from(*token).open()?));
            rest = more;
        }
        let mut tensors = Vec::new();
        while !rest.is_empty() {
            let (&[number, block, at, dtype, axes], more) = rest.split_first_chunk::<5>().ok_or_else(is_wrong)?;
            let (shape, more) = more.split_at_checked(axes as usize).ok_or_else(is_wrong)?;
            let shape: Vec<_> = shape.iter().map(|&side| side as usize).collect();
            let loan = loans.get(block as usize).ok_or_else(is_wrong)?;
            let dtype = *DType::ALL.get(dtype as usize).ok_or_else(is_wrong)?;
            // SAFETY: the other process has sent these numbers, and does not touch them before the loan is over.
            let array = unsafe { Array::between(loan.clone(), loan.numbers(), at as usize, dtype, &shape) }?;
            tensors.push((number, array.into_python(py, Library::PyTorch)?));
            rest = more;
        }
        let (mut number, mut left) = (0, tensors.into_iter().peekable());
        map(batch, 0, &mut |object| {
            number += 1;
            Ok(left
                .next_if(|(place, _)| *place == number - 1)
                .map_or(object, |(_, tensor)| tensor))
        })
    }
}
