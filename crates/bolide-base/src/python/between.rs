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
/// itself, or what `make` makes of its parts. Tensors that share memory still do so there, unless there is far more
/// between them than they have.
///
/// The message can be unpickled only once, because the memory of the numbers goes to another batch after that. It is an
/// `OSError` the second time.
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
    use std::ops::Range;
    use std::sync::Arc;

    use pyo3::types::PyList;

    use super::super::stack::{Looks, Numbers, class_of_pytorch, has_history, shape_of, sides};
    use super::super::{Array, DType, Library, function};
    use super::*;
    use crate::array::{ALIGNED, bytes_for};
    use crate::between::{self, Block, Token};
    use crate::{Error, intern};

    /// From so many bytes on, other Python code can run while they are copied.
    const LARGE: usize = 1 << 20;
    /// So many bytes between tensors that share memory cost next to nothing.
    const NEAR: usize = 64 << 10;
    /// What a message begins with. It has to be another number after each change of what follows, because a program that
    /// runs for days can start a process after somebody has put another version of this library in place.
    const FORMAT: u64 = 0xb011_de00_0000_0001;
    /// A message that is only a question begins with this one.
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
        numbers: Numbers,
        dtype: DType,
        shape: Vec<usize>,
        /// The addresses from its first number to its last one, with all that is between them.
        span: Range<usize>,
        /// The block that it is in, and where.
        place: Option<(usize, usize)>,
    }

    impl Piece {
        fn size(&self) -> usize {
            // One that repeats its numbers can have more of them than there are addresses.
            let sides = self.shape.iter();
            sides.fold(self.dtype.size(), |size, &side| size.saturating_mul(side))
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
            let shape = sides(shape_of(&found));
            let numbers = Numbers::of(&found, dtype, &shape);
            pieces.push(Piece {
                span: numbers.span(&shape, dtype.size()),
                numbers,
                dtype,
                shape,
                place: None,
            });
        }
        let mut blocks: Vec<Arc<Block>> = Vec::new();
        for piece in pieces.iter_mut().filter(|piece| piece.size() > 0) {
            if let Some((block, at)) = between::find(piece.numbers.start, piece.span.len()) {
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
        let mut message = vec![FORMAT, blocks.len() as u64];
        for piece in &pieces {
            let (block, at) = piece.place.expect("each piece is in a block now");
            let dtype = DType::ALL.iter().position(|&dtype| dtype == piece.dtype);
            let dtype = dtype.expect("all types are in this list");
            // How many numbers there are from one to the next along each axis, if there are gaps.
            let steps = piece.numbers.strides.iter().flatten();
            let steps = steps.map(|stride| stride / piece.dtype.size() as isize);
            message.extend([block, at, dtype, piece.shape.len(), steps.clone().count()].map(|number| number as u64));
            message.extend(piece.shape.iter().map(|&side| side as u64));
            message.extend(steps.map(|step| step as u64));
        }
        // Whoever has a token has to come for the block. So nothing can go wrong from here on.
        let tokens = blocks.iter().flat_map(|block| <[u64; 5]>::from(block.send()));
        message.splice(2..2, tokens);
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

    /// Some of the tensors that a list has in the order of their addresses: those that share memory, or a single one.
    struct Family {
        /// The addresses from the first number of all to the last one.
        span: Range<usize>,
        which: Range<usize>,
    }

    /// The families of all these tensors. If there is far more between those that share memory than they have, as for
    /// some small cutouts of a large image, each of them is alone.
    fn families(pieces: &[&mut Piece]) -> Vec<Family> {
        let alone = |i: usize| Family {
            span: pieces[i].span.clone(),
            which: i..i + 1,
        };
        let mut families = Vec::with_capacity(pieces.len());
        let mut first = 0;
        while first < pieces.len() {
            let Family { mut span, mut which } = alone(first);
            while let Some(next) = pieces.get(which.end).filter(|next| next.span.start < span.end) {
                span.end = span.end.max(next.span.end);
                which.end += 1;
            }
            first = which.end;
            let bytes = pieces[which.clone()].iter().map(|piece| piece.size());
            let bytes = bytes.fold(0, usize::saturating_add);
            if which.len() == 1 || span.len() <= bytes.saturating_mul(2).max(NEAR) {
                families.push(Family { span, which });
            } else {
                families.extend(which.map(alone));
            }
        }
        families
    }

    /// Bytes that go to one place of a block, side by side: numbers of this shape and size.
    struct Copy {
        numbers: Numbers,
        shape: Vec<usize>,
        size: usize,
        to: Range<usize>,
    }

    /// Copy all tensors that are in no block into one more, which has this number.
    ///
    /// What was one memory here is one there, as if PyTorch had sent it. So tensors that share some go there with all
    /// that is between them, and so does one that has a number in several places, which can be far larger than its
    /// memory. PyTorch cannot do that for us, because the first tensor has left the pickler when the second one comes.
    fn gather(py: Python<'_>, pieces: &mut [Piece], number: usize) -> Option<Arc<Block>> {
        let mut pieces: Vec<_> = pieces.iter_mut().filter(|piece| piece.place.is_none()).collect();
        pieces.sort_by_key(|piece| piece.span.start);
        let (mut end, mut copies) = (0, Vec::with_capacity(pieces.len()));
        for Family { span, which } in families(&pieces) {
            let start = usize::next_multiple_of(end, ALIGNED);
            let copy = match &mut pieces[which] {
                // Nobody needs the gaps of a tensor that is alone.
                [piece] if piece.size() < span.len() => {
                    piece.place = Some((number, start));
                    Copy {
                        to: start..start + piece.size(),
                        numbers: Numbers {
                            start: piece.numbers.start,
                            strides: piece.numbers.strides.take(),
                        },
                        shape: piece.shape.clone(),
                        size: piece.dtype.size(),
                    }
                }
                pieces => {
                    // Each of several has to begin at a multiple of the size of its numbers, as it does here.
                    let start = start + if pieces.len() > 1 { span.start % ALIGNED } else { 0 };
                    for piece in &mut *pieces {
                        piece.place = Some((number, start + piece.numbers.start.addr() - span.start));
                    }
                    Copy {
                        to: start..start + span.len(),
                        numbers: Numbers {
                            start: pieces[0].numbers.start,
                            strides: None,
                        },
                        shape: Vec::new(),
                        size: 1,
                    }
                }
            };
            end = copy.to.end;
            copies.push(copy);
        }
        let block = between::room(end)?;
        let copy = || {
            // SAFETY: nobody else has the block, and `room` gives at least so many bytes.
            let out = unsafe { &mut *block.numbers().as_ptr() };
            for Copy {
                numbers,
                shape,
                size,
                to,
            } in copies.into_iter().filter(|copy| !copy.to.is_empty())
            {
                // SAFETY: PyTorch says that these numbers are there, and the caller has the tensors.
                unsafe { numbers.copy(&shape, size, 0, &mut out[to]) };
            }
        };
        if end < LARGE {
            copy()
        } else {
            py.detach(copy)
        }
        Some(block)
    }

    fn bytes(message: impl IntoIterator<Item = u64>) -> Vec<u8> {
        message.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    /// What was packed.
    pub fn unpack<'py>(message: &[u8], parcel: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = parcel.py();
        let (words, _) = message.as_chunks::<8>();
        let words: Vec<_> = words.iter().map(|&word| u64::from_le_bytes(word)).collect();
        let Some((&format, rest)) = words.split_first() else {
            return Ok(parcel);
        };
        let is_wrong = || PyErr::from(Error::Internal("this message of another process is damaged".into()));
        if format == KNOCK {
            let (token, _) = rest.split_first_chunk::<5>().ok_or_else(is_wrong)?;
            // If it cannot be opened, nobody hears of it, and everything goes on as PyTorch does it.
            drop(Token::from(*token).open());
            return Ok(parcel);
        }
        if format != FORMAT {
            let text = "the other process has another version of this library, so the program has to be started again";
            return Err(Error::Internal(text.into()).into());
        }
        let (&blocks, mut rest) = rest.split_first().ok_or_else(is_wrong)?;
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
            let (&[block, at, dtype, axes, steps], more) = rest.split_first_chunk::<5>().ok_or_else(is_wrong)?;
            let (shape, more) = more.split_at_checked(axes as usize).ok_or_else(is_wrong)?;
            let (steps, more) = more.split_at_checked(steps as usize).ok_or_else(is_wrong)?;
            let shape: Vec<_> = shape.iter().map(|&side| side as usize).collect();
            let loan = loans.get(block as usize).ok_or_else(is_wrong)?;
            let dtype = *DType::ALL.get(dtype as usize).ok_or_else(is_wrong)?;
            let of_shape = |shape: &[usize]| {
                // SAFETY: the other process has sent these numbers, and does not touch them before the loan is over.
                let array = unsafe { Array::between(loan.clone(), loan.numbers(), at as usize, dtype, shape) }?;
                array.into_python(py, Library::PyTorch)
            };
            tensors.append(if steps.is_empty() {
                of_shape(&shape)?
            } else {
                // How many numbers there are up to the last one, with all that is between them.
                let more = |count: u64, (&side, step): (&usize, &u64)| {
                    let way = (side as u64).checked_sub(1)?.checked_mul(*step)?;
                    count.checked_add(way)
                };
                let count = shape.iter().zip(steps).try_fold(1, more).ok_or_else(is_wrong)?;
                let all = of_shape(&[count as usize])?;
                all.call_method1(intern!(py, "as_strided"), (shape, steps))?
            })?;
            rest = more;
        }
        loads(parcel, tensors)
    }
}
