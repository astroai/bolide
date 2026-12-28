//! Numbers for a GPU, piece by piece.
//!
//! A GPU can fetch numbers by itself from memory that is promised to stay in its place, which PyTorch calls pinned.
//! That is many times as quick as from any other memory, and the processor can do something else meanwhile. But such
//! memory takes long to get, and is lost for everybody else. So there are a few pieces of it, which are used again and
//! again: while the GPU fetches what is in one of them, the next one is filled.

use std::ops::Range;

use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::View;
use crate::lock::Lock;
use crate::{Array, DType, Error, intern, pool};

/// The bytes of a piece, or at least so many.
pub const PIECE: usize = 4 << 20;
/// One is fetched while another one is filled. The third lets either of them be late.
const PIECES: usize = 3;
/// There are others for somebody who brings so many bytes and more. Each has room for several images, which threads
/// read side by side.
const MANY: usize = 16 << 20;
const LARGE_PIECE: usize = 16 << 20;
const LARGE_PIECES: usize = 2;
/// What PyTorch does with fewer bytes takes as long.
pub const LEAST: usize = 1 << 20;
/// So many bytes of pieces wait for the next readers. Those of others are given back.
const KEPT: usize = 64 << 20;
/// A thread copies so many bytes at a time.
const COPIED: usize = 256 << 10;
/// Each of several tensors in a piece begins at a multiple of so many bytes.
const APART: usize = 4 << 10;

struct Piece {
    /// Bytes for PyTorch, and the same ones for us.
    tensor: Py<PyAny>,
    memory: View,
    /// It has passed when the GPU has got all that was in this piece.
    event: Py<PyAny>,
}

/// The pieces for one reader and one GPU.
struct Pieces {
    gpu: usize,
    /// The bytes of each of them.
    size: usize,
    all: Vec<Piece>,
    next: usize,
}

/// Those that nobody uses now. The GPU can still be fetching from them.
static IDLE: Lock<Vec<Pieces>> = Lock::new(Vec::new());

/// A stream for each GPU, on which it fetches from us, so that it does not have to finish first what the caller has
/// asked for. All readers share it, because memory of a GPU that was used on one stream is not used again on another
/// one.
static STREAMS: Lock<Vec<(usize, Py<PyAny>)>> = Lock::new(Vec::new());

fn our_stream<'py>(cuda: &Bound<'py, PyAny>, gpu: usize) -> PyResult<Bound<'py, PyAny>> {
    let py = cuda.py();
    let find = || {
        let streams = STREAMS.lock();
        let found = streams.iter().find(|(of, _)| *of == gpu);
        found.map(|(_, stream)| stream.clone_ref(py).into_bound(py))
    };
    if let Some(stream) = find() {
        return Ok(stream);
    }
    let made = cuda.call_method1(intern!(py, "Stream"), (gpu,))?.unbind();
    STREAMS.lock().push((gpu, made));
    // Another thread can have been quicker, and then everybody uses that one.
    Ok(find().expect("there is one now"))
}

/// Give the pieces back that nobody uses now.
pub fn give_back() {
    let idle = std::mem::take(&mut *IDLE.lock());
    drop(idle);
}

impl Pieces {
    fn take(torch: &Bound<'_, PyModule>, gpu: usize, (count, size): (usize, usize)) -> PyResult<Pieces> {
        let mut idle = IDLE.lock();
        let found = idle.iter().position(|pieces| (pieces.gpu, pieces.size) == (gpu, size));
        let found = found.map(|at| idle.swap_remove(at));
        drop(idle);
        if let Some(pieces) = found {
            return Ok(pieces);
        }
        let py = torch.py();
        let settings = PyDict::new(py);
        settings.set_item("dtype", torch.getattr("uint8")?)?;
        settings.set_item("device", "cpu")?;
        settings.set_item("pin_memory", true)?;
        let cuda = torch.getattr("cuda")?;
        let event = cuda.getattr("Event")?;
        let piece = || {
            let tensor = torch.call_method("empty", (size,), Some(&settings))?;
            Ok(Piece {
                memory: View::of(&tensor)?,
                tensor: tensor.unbind(),
                event: event.call0()?.unbind(),
            })
        };
        Ok(Pieces {
            gpu,
            size,
            all: (0..count).map(|_| piece()).collect::<PyResult<_>>()?,
            next: 0,
        })
    }

    /// All bytes of the pieces.
    fn bytes(&self) -> usize {
        self.size * self.all.len()
    }

    /// Wait until the GPU has got everything from the piece that is used next, and with it all that was sent before.
    fn wait(&self, py: Python<'_>, piece: usize) -> PyResult<()> {
        // PyTorch lets other threads of Python go on meanwhile.
        self.all[piece].event.call_method0(py, intern!(py, "synchronize"))?;
        Ok(())
    }
}

/// Until this goes away, what the thread asks of a GPU is done on this stream.
struct On<'py>(Bound<'py, PyAny>);

impl<'py> On<'py> {
    fn new(cuda: &Bound<'py, PyAny>, stream: &Bound<'py, PyAny>) -> PyResult<On<'py>> {
        let py = cuda.py();
        let context = cuda.call_method1(intern!(py, "stream"), (stream,))?;
        context.call_method0(intern!(py, "__enter__"))?;
        Ok(On(context))
    }
}

impl Drop for On<'_> {
    fn drop(&mut self) {
        let py = self.0.py();
        // Nobody could do anything about an error here.
        let _ = self
            .0
            .call_method1(intern!(py, "__exit__"), (py.None(), py.None(), py.None()));
    }
}

/// A GPU that gets numbers from us.
///
/// What [`Gpu::bring`] and [`Gpu::send`] return is only complete after [`Gpu::finish`].
pub struct Gpu<'py> {
    torch: Bound<'py, PyModule>,
    cuda: Bound<'py, PyAny>,
    device: Bound<'py, PyAny>,
    /// The one on which the caller will use the numbers, and the one on which they come.
    stream: Bound<'py, PyAny>,
    ours: Bound<'py, PyAny>,
    /// They go back to where they came from in the end.
    pieces: Option<Pieces>,
    has_sent: bool,
}

impl Drop for Gpu<'_> {
    fn drop(&mut self) {
        let Some(pieces) = self.pieces.take() else { return };
        let mut idle = IDLE.lock();
        let rest = if idle.iter().map(Pieces::bytes).sum::<usize>() + pieces.bytes() <= KEPT {
            idle.push(pieces);
            None
        } else {
            Some(pieces)
        };
        drop(idle);
        drop(rest);
    }
}

impl<'py> Gpu<'py> {
    /// The GPU that PyTorch knows as `device`, which is "cuda" or "cuda:1", also if AMD made it. It is None for any
    /// other device, and if there is no memory to be had that stays in its place. Then PyTorch has to find a way.
    pub fn of(device: &Bound<'py, PyAny>) -> PyResult<Option<Gpu<'py>>> {
        Gpu::for_bytes(device, 0)
    }

    /// The same for somebody who brings about so many bytes. If they are many, the pieces are [larger](Gpu::piece).
    pub fn for_bytes(device: &Bound<'py, PyAny>, bytes: usize) -> PyResult<Option<Gpu<'py>>> {
        let py = device.py();
        let name = device.str()?;
        let Some(number) = name.to_str()?.strip_prefix("cuda") else {
            return Ok(None);
        };
        let torch = py.import(intern!(py, "torch"))?;
        let cuda = torch.getattr(intern!(py, "cuda"))?;
        let gpu = match number.strip_prefix(':').map(str::parse) {
            Some(Ok(gpu)) => gpu,
            Some(Err(_)) => return Ok(None),
            None => cuda.call_method0(intern!(py, "current_device"))?.extract()?,
        };
        let kind = if bytes < MANY {
            (PIECES, PIECE)
        } else {
            (LARGE_PIECES, LARGE_PIECE)
        };
        let Ok(pieces) = Pieces::take(&torch, gpu, kind) else {
            return Ok(None);
        };
        Ok(Some(Gpu {
            stream: cuda.call_method1(intern!(py, "current_stream"), (gpu,))?,
            ours: our_stream(&cuda, gpu)?,
            torch,
            cuda,
            device: device.clone(),
            pieces: Some(pieces),
            has_sent: false,
        }))
    }

    /// The proof that this thread is attached to Python.
    pub fn py(&self) -> Python<'py> {
        self.device.py()
    }

    /// The most bytes that go into a piece.
    pub fn piece(&self) -> usize {
        self.pieces.as_ref().expect("they stay until the end").size
    }

    /// A tensor on the GPU, and the same memory as bytes. What is in it can be anything.
    fn room(&self, dtype: DType, shape: &[usize]) -> PyResult<[Bound<'py, PyAny>; 2]> {
        let (py, torch) = (self.device.py(), &self.torch);
        let settings = PyDict::new(py);
        settings.set_item(intern!(py, "dtype"), torch.getattr(dtype.name())?)?;
        settings.set_item(intern!(py, "device"), &self.device)?;
        let made = torch.call_method(intern!(py, "empty"), (PyTuple::new(py, shape)?,), Some(&settings))?;
        let bytes = made.call_method1(intern!(py, "view"), (-1,))?;
        let bytes = bytes.call_method1(intern!(py, "view"), (torch.getattr(intern!(py, "uint8"))?,))?;
        // This memory belongs to our stream. Nobody else may get it before the caller's stream is done with it.
        made.call_method1(intern!(py, "record_stream"), (&self.stream,))?;
        Ok([made, bytes])
    }

    /// A tensor whose numbers follow each other in pieces. `lengths` has the number of bytes in each of them, which is
    /// up to [`Gpu::piece`], and `fill` gets the number of the piece and the memory for it, one after the other. The
    /// inner error is one of `fill`, and the outer one says that PyTorch or the GPU has failed.
    pub fn bring<E: Send>(
        &mut self,
        dtype: DType,
        shape: &[usize],
        lengths: impl IntoIterator<Item = usize>,
        mut fill: impl FnMut(usize, &mut [u8]) -> Result<(), E> + Send,
    ) -> PyResult<Result<Bound<'py, PyAny>, E>> {
        let py = self.device.py();
        let _on = On::new(&self.cuda, &self.ours)?;
        let [made, bytes] = self.room(dtype, shape)?;
        let mut at = 0;
        for (i, length) in lengths.into_iter().enumerate() {
            let to = bytes.call_method1(intern!(py, "narrow"), (0, at, length))?;
            let fill = |mut memory: Vec<&mut [u8]>| memory.pop().map_or(Ok(()), |memory| fill(i, memory));
            if let Err(error) = self.fill_next(&[(0..length, to)], fill)? {
                return Ok(Err(error));
            }
            at += length;
        }
        if at != dtype.size() * shape.iter().product::<usize>() {
            return Err(Error::Internal(format!("{at} bytes are not {shape:?} numbers")).into());
        }
        Ok(Ok(made))
    }

    /// Many tensors, each of which has no more bytes than a [piece](Gpu::piece). As many as there is room for go into
    /// each of them, and `fill` gets the number of the first one of these and the memory for each. So threads can fill
    /// it for several tensors at the same time, and the GPU gets all of them while they fill the next piece.
    pub fn bring_many<E: Send>(
        &mut self,
        kinds: &[(DType, &[usize])],
        mut fill: impl FnMut(usize, Vec<&mut [u8]>) -> Result<(), E> + Send,
    ) -> PyResult<Result<Vec<Bound<'py, PyAny>>, E>> {
        let _on = On::new(&self.cuda, &self.ours)?;
        let mut made = Vec::with_capacity(kinds.len());
        while made.len() < kinds.len() {
            let (first, mut end, mut together) = (made.len(), 0, Vec::new());
            for &(dtype, shape) in &kinds[first..] {
                let (start, bytes) = (end, dtype.size() * shape.iter().product::<usize>());
                if start + bytes > self.piece() {
                    break;
                }
                let [tensor, room] = self.room(dtype, shape)?;
                made.push(tensor);
                together.push((start..start + bytes, room));
                end = (start + bytes).next_multiple_of(APART);
            }
            if together.is_empty() {
                return Err(Error::Internal("there is no room in a piece for this tensor".into()).into());
            }
            if let Err(error) = self.fill_next(&together, |memory| fill(first, memory))? {
                return Ok(Err(error));
            }
        }
        Ok(Ok(made))
    }

    /// So many rows go into a piece if somebody brings `rows` of them, which have so many bytes in each tensor. It is 0
    /// if there is no room for a single one.
    pub fn rows_at_once(&self, rows: usize, bytes_of_row: &[usize]) -> usize {
        let bytes: usize = bytes_of_row.iter().sum();
        let room = (rows * bytes / 4).clamp(PIECE, self.piece());
        room.saturating_sub(APART * bytes_of_row.len()) / bytes.max(1)
    }

    /// Several tensors with the same number of rows, which is the first axis of each. There are some rows of all of
    /// them in each piece, and `fill` gets which ones and the memory for each tensor. A piece has room for `at_once` of
    /// them, as [`Gpu::rows_at_once`] says.
    pub fn bring_rows<E: Send>(
        &mut self,
        rows: usize,
        at_once: usize,
        kinds: &[(DType, Vec<usize>)],
        mut fill: impl FnMut(Range<usize>, Vec<&mut [u8]>) -> Result<(), E> + Send,
    ) -> PyResult<Result<Vec<Bound<'py, PyAny>>, E>> {
        let py = self.device.py();
        let _on = On::new(&self.cuda, &self.ours)?;
        let (mut made, mut rooms) = (Vec::with_capacity(kinds.len()), Vec::with_capacity(kinds.len()));
        for (dtype, shape) in kinds {
            let [tensor, room] = self.room(*dtype, shape)?;
            made.push(tensor);
            rooms.push((room, dtype.size() * shape[1..].iter().product::<usize>()));
        }
        for start in (0..rows).step_by(at_once.max(1)) {
            let these = start..rows.min(start.saturating_add(at_once));
            let (mut end, mut ranges) = (0, Vec::with_capacity(rooms.len()));
            for (room, bytes) in &rooms {
                let (at, length) = (end, these.len() * bytes);
                let to = room.call_method1(intern!(py, "narrow"), (0, start * bytes, length))?;
                ranges.push((at..at + length, to));
                end = (at + length).next_multiple_of(APART);
            }
            if let Err(error) = self.fill_next(&ranges, |memory| fill(these, memory))? {
                return Ok(Err(error));
            }
        }
        Ok(Ok(made))
    }

    /// Fill the next piece as soon as the GPU has got what was in it, and let it get this then. Each range of the piece
    /// is for one tensor, and they are in its order.
    fn fill_next<E: Send>(
        &mut self,
        ranges: &[(Range<usize>, Bound<'py, PyAny>)],
        fill: impl FnOnce(Vec<&mut [u8]>) -> Result<(), E> + Send,
    ) -> PyResult<Result<(), E>> {
        let py = self.device.py();
        let pieces = self.pieces.as_mut().expect("they stay until the end");
        pieces.wait(py, pieces.next)?;
        let piece = &mut pieces.all[pieces.next];
        let (mut rest, mut at, mut memory) = (piece.memory.bytes_mut()?, 0, Vec::with_capacity(ranges.len()));
        for (range, _) in ranges {
            let (this, others) = rest[range.start - at..].split_at_mut(range.len());
            (rest, at) = (others, range.end);
            memory.push(this);
        }
        if let Err(error) = py.detach(|| fill(memory)) {
            return Ok(Err(error));
        }
        let later = PyDict::new(py);
        later.set_item(intern!(py, "non_blocking"), true)?;
        for (range, to) in ranges {
            let place = (0, range.start, range.len());
            let from = piece.tensor.bind(py).call_method1(intern!(py, "narrow"), place)?;
            to.call_method(intern!(py, "copy_"), (from,), Some(&later))?;
        }
        piece.event.call_method1(py, intern!(py, "record"), (&self.ours,))?;
        (pieces.next, self.has_sent) = ((pieces.next + 1) % pieces.all.len(), true);
        Ok(Ok(()))
    }

    /// The same for numbers that are in memory already.
    pub fn send(&mut self, dtype: DType, shape: &[usize], bytes: &[u8]) -> PyResult<Bound<'py, PyAny>> {
        let most = (bytes.len() / 4).next_multiple_of(COPIED).clamp(PIECE, self.piece());
        let lengths = bytes.chunks(most).map(<[u8]>::len);
        let copy = |i: usize, piece: &mut [u8]| {
            let parts = piece.chunks_mut(COPIED).zip(bytes[i * most..].chunks(COPIED));
            pool::run_each(parts.collect(), pool::available(), |(to, from)| {
                to.copy_from_slice(from);
                Ok::<_, Error>(())
            })
        };
        Ok(self.bring(dtype, shape, lengths, copy)??)
    }

    /// Wait until the GPU has everything.
    pub fn finish(self) -> PyResult<()> {
        let pieces = self.pieces.as_ref().expect("they stay until the end");
        if self.has_sent {
            let count = pieces.all.len();
            pieces.wait(self.device.py(), (pieces.next + count - 1) % count)?;
        }
        Ok(())
    }
}

impl Array {
    /// The numbers as a tensor of PyTorch on this device.
    pub fn into_torch_on<'py>(self, device: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let bytes = self.bytes();
        if bytes.len() >= LEAST
            && let Some(mut gpu) = Gpu::for_bytes(device, bytes.len())?
        {
            let made = gpu.send(self.dtype(), self.shape(), bytes)?;
            gpu.finish()?;
            return Ok(made);
        }
        let py = device.py();
        let tensor = self.into_python(py, super::Library::PyTorch)?;
        tensor.call_method1(intern!(py, "to"), (device,))?.into_bound_py_any(py)
    }
}
