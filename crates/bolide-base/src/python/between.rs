//! Batches that go from a worker process to the main one, in [memory that comes back](crate::between).
//!
//! PyTorch sends each tensor in new shared memory, and through a connection of its own. Here the tensors of a batch that
//! [`shared_room`] has made stay where they are, and all others go together into one more block. What is left for the queue
//! is a message of some hundred bytes.
//!
//! Only pickle knows how all the objects of a batch hang together. So it takes them apart and puts them together again, and
//! a tensor that goes in a block is a number for it.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyTuple};
use pyo3::wrap_pyfunction;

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

/// A batch on its way to another process. It is only there to be pickled, and what the other process gets is the batch
/// itself, or what `make` makes of its parts. The message can be unpickled only once, because the memory of the numbers
/// goes to another batch after that. It is an `OSError` the second time.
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
        let both = (&self.batch, &self.make).into_pyobject(py)?;
        #[cfg(target_os = "linux")]
        let (message, parcel) = parcel::pack(both)?;
        #[cfg(not(target_os = "linux"))]
        let (message, parcel) = (Vec::new(), both);
        let arrive = ARRIVE.get(py).map(|arrive| arrive.bind(py));
        (arrive, (PyBytes::new(py, &message), parcel)).into_pyobject(py)
    }
}

/// What [`Leaving`] becomes in the other process. The parcel has the batch and the function that makes something of it. It is
/// pickled if there are tensors for it in the message.
#[pyfunction]
fn arrive<'py>(message: &[u8], parcel: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    #[cfg(target_os = "linux")]
    let parcel = parcel::unpack(message, parcel)?;
    #[cfg(not(target_os = "linux"))]
    let _ = message;
    let (batch, make): (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>) = parcel.extract()?;
    match make {
        Some(make) => make.call1(batch.cast_into::<PyTuple>()?),
        None => Ok(batch),
    }
}

#[cfg(target_os = "linux")]
mod parcel {
    use std::collections::HashMap;
    use std::sync::Arc;

    use pyo3::types::PyList;

    use super::super::stack::{Looks, class_of_pytorch, has_history, shape_of, sides, strides_of};
    use super::super::{Array, DType, Library, function, view};
    use super::*;
    use crate::array::{ALIGNED, bytes_for};
    use crate::between::{self, Block, Token};
    use crate::{Error, intern};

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

    /// Says for each object on its way through a pickler whether it is a tensor that can go in a block, and gives it a number
    /// then.
    #[pyclass(module = "bolide")]
    struct Taker {
        looks: Looks,
        tensors: Vec<Py<PyAny>>,
        /// The number of each tensor, by its address.
        numbers: HashMap<usize, usize>,
    }

    #[pymethods]
    impl Taker {
        fn __call__(&mut self, object: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
            if self.looks.at(object)?.is_none() || has_history(object)? {
                return Ok(None);
            }
            let new = self.tensors.len();
            let number = *self.numbers.entry(object.as_ptr().addr()).or_insert(new);
            if number == new {
                self.tensors.push(object.clone().unbind());
            }
            Ok(Some(number))
        }
    }

    /// A tensor that goes in a block.
    struct Piece {
        start: *const u8,
        dtype: DType,
        shape: Vec<usize>,
        /// Bytes from one number to the next along each axis, if there are gaps.
        strides: Option<Vec<isize>>,
        /// The block that it is in, and where.
        place: Option<(usize, usize)>,
    }

    impl Piece {
        fn size(&self) -> usize {
            self.shape.iter().product::<usize>() * self.dtype.size()
        }
    }

    /// A message with all tensors of a batch that can go in blocks, and what is left of the batch, pickled. If no tensor
    /// can, the message is only a question or nothing, and the batch stays as it is.
    pub fn pack<'py>(both: Bound<'py, PyTuple>) -> PyResult<(Vec<u8>, Bound<'py, PyAny>)> {
        let py = both.py();
        if !between::is_answered() {
            // Then the tensors go as PyTorch sends them, and a question with them.
            let knock = between::knock().map(|token| (KNOCK, <[u64; 5]>::from(token)));
            let message = knock.map_or(Vec::new(), |(knock, token)| bytes([knock].into_iter().chain(token)));
            return Ok((message, both.into_any()));
        }
        // Nobody has a tensor of a library that is not there.
        let has_pytorch = py.import("sys")?.getattr("modules")?.contains("torch")?;
        let Some(looks) = has_pytorch
            .then(|| Looks::of(class_of_pytorch(py)?))
            .transpose()?
            .flatten()
        else {
            return Ok((Vec::new(), both.into_any()));
        };
        let (tensors, numbers) = (Vec::new(), HashMap::new());
        let taker = Bound::new(
            py,
            Taker {
                looks,
                tensors,
                numbers,
            },
        )?;
        let rest = dumps(&both, &taker)?;
        let taker = taker.borrow();
        let mut pieces = Vec::new();
        // Other code can have run since the pickler has seen them. From here on it cannot, or only while many bytes are
        // copied, as in PyTorch itself.
        for tensor in &taker.tensors {
            let changed = || Error::Argument("a tensor changed while its batch was on its way".into());
            let (found, dtype) = taker.looks.at(tensor.bind(py))?.ok_or_else(changed)?;
            let (shape, strides) = (sides(shape_of(&found)), strides_of(&found, dtype));
            let has_gaps = !strides.is_empty() && !view::has_no_gaps(&shape, &strides, dtype.size());
            pieces.push(Piece {
                start: found.start(),
                dtype,
                shape,
                strides: has_gaps.then_some(strides),
                place: None,
            });
        }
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
        if pieces.iter().any(|piece| piece.place.is_none()) {
            let Some(block) = gather(py, &mut pieces, blocks.len()) else {
                return Ok((Vec::new(), both.into_any()));
            };
            blocks.push(block);
        }
        let mut message = vec![blocks.len() as u64];
        for piece in &pieces {
            let (block, at) = piece.place.expect("each piece is in a block now");
            let dtype = DType::ALL.iter().position(|&dtype| dtype == piece.dtype);
            let dtype = dtype.expect("all types are in this list");
            message.extend([block, at, dtype, piece.shape.len()].map(|number| number as u64));
            message.extend(piece.shape.iter().map(|&side| side as u64));
        }
        // Whoever has a token has to come for the block. So nothing can go wrong from here on.
        let tokens = blocks.iter().flat_map(|block| <[u64; 5]>::from(block.send()));
        message.splice(1..1, tokens);
        Ok((bytes(message), rest))
    }

    /// Pickle an object as `multiprocessing` does it, with numbers in place of the tensors that somebody takes.
    fn dumps<'py>(object: &Bound<'py, PyTuple>, taker: &Bound<'py, Taker>) -> PyResult<Bound<'py, PyAny>> {
        static PICKLER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        let py = object.py();
        let file = py.import("io")?.call_method0("BytesIO")?;
        const NEWEST: i32 = -1;
        let pickler = function(py, &PICKLER, "multiprocessing.reduction", "ForkingPickler")?.call1((&file, NEWEST))?;
        pickler.setattr(intern!(py, "persistent_id"), taker)?;
        pickler.call_method1(intern!(py, "dump"), (object,))?;
        file.call_method0(intern!(py, "getvalue"))
    }

    /// The object again, with these tensors in place of their numbers.
    fn loads<'py>(pickled: Bound<'py, PyAny>, tensors: Bound<'py, PyList>) -> PyResult<Bound<'py, PyAny>> {
        static UNPICKLER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        let py = pickled.py();
        let file = py.import("io")?.call_method1("BytesIO", (pickled,))?;
        let unpickler = function(py, &UNPICKLER, "pickle", "Unpickler")?.call1((file,))?;
        unpickler.setattr(
            intern!(py, "persistent_load"),
            tensors.getattr(intern!(py, "__getitem__"))?,
        )?;
        unpickler.call_method0(intern!(py, "load"))
    }

    /// Copy all tensors that are in no block into one more, which has this number.
    fn gather(py: Python<'_>, pieces: &mut [Piece], number: usize) -> Option<Arc<Block>> {
        let mut size = 0;
        for piece in pieces.iter().filter(|piece| piece.place.is_none()) {
            size = usize::next_multiple_of(size, ALIGNED) + piece.size();
        }
        let block = between::room(size)?;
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
                // SAFETY: PyTorch says that these numbers are there, and the caller has the tensors.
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
        Some(block)
    }

    /// Where the numbers of a tensor are, for a thread without Python.
    #[derive(Clone, Copy)]
    struct From(*const u8);

    // SAFETY: this is only an address.
    unsafe impl Send for From {}

    fn bytes(message: impl IntoIterator<Item = u64>) -> Vec<u8> {
        message.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    /// What was packed.
    pub fn unpack<'py>(message: &[u8], parcel: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = parcel.py();
        let (words, _) = message.as_chunks::<8>();
        let words: Vec<_> = words.iter().map(|&word| u64::from_le_bytes(word)).collect();
        let Some((&blocks, mut rest)) = words.split_first() else {
            return Ok(parcel);
        };
        let is_wrong = || PyErr::from(Error::Internal("this message of another process is damaged".into()));
        if blocks == KNOCK {
            let (token, _) = rest.split_first_chunk::<5>().ok_or_else(is_wrong)?;
            // If it cannot be opened, nobody hears of it, and everything goes on as PyTorch does it.
            drop(Token::from(*token).open());
            return Ok(parcel);
        }
        // All of them, also if one cannot be opened, because the other process waits until they are back.
        let mut loans = Vec::new();
        for _ in 0..blocks {
            let (token, more) = rest.split_first_chunk::<5>().ok_or_else(is_wrong)?;
            loans.push(Token::from(*token).open().map(Arc::new));
            rest = more;
        }
        let loans = loans.into_iter().collect::<Result<Vec<_>, _>>()?;
        let tensors = PyList::empty(py);
        while !rest.is_empty() {
            let (&[block, at, dtype, axes], more) = rest.split_first_chunk::<4>().ok_or_else(is_wrong)?;
            let (shape, more) = more.split_at_checked(axes as usize).ok_or_else(is_wrong)?;
            let shape: Vec<_> = shape.iter().map(|&side| side as usize).collect();
            let loan = loans.get(block as usize).ok_or_else(is_wrong)?;
            let dtype = *DType::ALL.get(dtype as usize).ok_or_else(is_wrong)?;
            // SAFETY: the other process has sent these numbers, and does not touch them before the loan is over.
            let array = unsafe { Array::between(loan.clone(), loan.numbers(), at as usize, dtype, &shape) }?;
            tensors.append(array.into_python(py, Library::PyTorch)?)?;
            rest = more;
        }
        loads(parcel, tensors)
    }
}
