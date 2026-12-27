//! Many tensors as one, and some rows of many tensors: what a training loader does with its samples.

use std::ops::Range;

use pyo3::exceptions::PyIndexError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyTuple, PyType};

use super::dlpack::{self, Exchange, Tensor};
use super::view::{self, View};
use super::{Library, function};
use crate::padding::place;
use crate::{Array, DType, Error, Result, intern, pool, stores};

/// From so many bytes on, other threads help, and other Python code can run meanwhile.
const LARGE: usize = 1 << 20;
/// A thread copies so many bytes at a time. Numbers of every type end where such a part does.
const PART: usize = 256 << 10;
/// Rows can be anywhere in a column, so the processor has to hear so many rows ahead which ones come. Of long ones it only
/// gets so many bytes, and sees by itself how they go on.
const AHEAD: usize = 16;
const LINES: usize = 256;
/// A column with no more bytes than this is in the caches of the processor anyway.
const NEAR: usize = 256 << 10;
/// PyTorch needs less time for each tensor than we do. It has new memory for every large result, and one thread.
const SMALL: usize = 4 << 10;
const FEW: usize = 256 << 10;

/// Looks at the memory of many tensors of one class. Nobody counts that it is in use, so what it says is true for as long
/// as somebody has the tensor and does not change its size.
pub(super) struct Looks {
    class: Py<PyType>,
    look: unsafe extern "C" fn(*mut ffi::PyObject, *mut Tensor) -> std::ffi::c_int,
    /// PyTorch can keep signs in a flag, and DLPack does not tell.
    is_neg: Option<Py<PyAny>>,
    is_conj: Option<Py<PyAny>>,
}

impl Looks {
    /// For tensors of this class. It is None if their library has no function in C to look at them.
    pub(super) fn of(class: Bound<'_, PyType>) -> PyResult<Option<Looks>> {
        let py = class.py();
        let Some(look) = Exchange::of(&class)?.and_then(|exchange| exchange.look) else {
            return Ok(None);
        };
        let is_neg = class.getattr_opt(intern!(py, "is_neg"))?;
        let is_conj = class.getattr_opt(intern!(py, "is_conj"))?;
        Ok(Some(Looks {
            class: class.unbind(),
            look,
            is_neg: is_neg.map(Bound::unbind),
            is_conj: is_conj.map(Bound::unbind),
        }))
    }

    /// Where the numbers of a tensor are, and of which type. It is None if the tensor is of another class or on another
    /// device, if a flag changes what its numbers mean, or if they are nowhere in memory.
    pub(super) fn at(&self, object: &Bound<'_, PyAny>) -> PyResult<Option<(Tensor, DType)>> {
        let py = object.py();
        let has = |flag: &Option<Py<PyAny>>| match flag {
            Some(flag) => flag.bind(py).call1((object,))?.is_truthy(),
            None => Ok(false),
        };
        if !object.get_type().is(&self.class) || has(&self.is_neg)? {
            return Ok(None);
        }
        let Some((tensor, dtype)) = self.look(object) else {
            return Ok(None);
        };
        // Only complex numbers can have this flag. A look is only worth something if it comes last.
        if dtype.unit() == dtype.size() {
            return Ok(Some((tensor, dtype)));
        }
        Ok(if has(&self.is_conj)? { None } else { self.look(object) })
    }

    fn look(&self, object: &Bound<'_, PyAny>) -> Option<(Tensor, DType)> {
        let mut tensor = Tensor::nothing();
        // SAFETY: this is the function for exactly this type.
        if unsafe { (self.look)(object.as_ptr(), &mut tensor) } != 0 {
            drop(PyErr::take(object.py()));
            return None;
        }
        let dtype = tensor.dtype.dtype().filter(|_| tensor.device[0] == dlpack::CPU)?;
        // PyTorch has tensors that only know their shape.
        if tensor.data.is_null() && !shape_of(&tensor).contains(&0) {
            return None;
        }
        Some((tensor, dtype))
    }
}

/// The shape as the library has it.
pub(super) fn shape_of(tensor: &Tensor) -> &[i64] {
    // SAFETY: there is an entry for every axis, and whoever looks at a tensor has it.
    unsafe { view::list(tensor.shape, tensor.ndim as usize) }
}

/// How many numbers there are from one to the next along each axis. The list is empty if the library says that there
/// are no gaps.
fn steps_of(tensor: &Tensor) -> &[i64] {
    // SAFETY: as above, and it is null if there are none.
    unsafe { view::list(tensor.strides, tensor.ndim as usize) }
}

/// The same in bytes.
fn strides_of(tensor: &Tensor, dtype: DType) -> Vec<isize> {
    let steps = steps_of(tensor).iter();
    steps.map(|&step| step as isize * dtype.size() as isize).collect()
}

/// Whether PyTorch would have to know how a result came about. What we make has no history.
pub(super) fn has_history(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let answer = object.getattr_opt(intern!(object.py(), "requires_grad"))?;
    Ok(answer.is_some_and(|answer| answer.is_truthy().unwrap_or(true)))
}

pub(super) fn class_of_pytorch(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    static CLASS: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    Ok(function(py, &CLASS, "torch", "Tensor")?.cast::<PyType>()?.clone())
}

/// A tensor that the caller has made for a result, and where its numbers go. `room` gets the shape and the name of the type.
/// It is None if there is no `room`, or if that gives None, and so leaves it to us.
pub fn room_for<'py>(
    py: Python<'py>,
    room: Option<&Bound<'py, PyAny>>,
    dtype: DType,
    shape: &[usize],
) -> PyResult<Option<(Bound<'py, PyAny>, View)>> {
    let Some(room) = room else { return Ok(None) };
    let sides = PyTuple::new(py, shape)?;
    let made = room.call1((&sides, dtype.name()))?;
    if made.is_none() {
        return Ok(None);
    }
    let view = View::of_argument(&made, "room")?;
    if (view.dtype(), view.shape()) != (dtype, shape) {
        let what = format!("room has to give {} of the shape {sides}", dtype.name());
        return Err(Error::Argument(what).into());
    }
    Ok(Some((made, view)))
}

/// A tensor of PyTorch in memory of ours, which is used again. It can hold any numbers until somebody has written all of
/// them. It is None if we do not know this type.
#[pyfunction]
pub fn room<'py>(py: Python<'py>, shape: Vec<usize>, dtype: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(dtype) = DType::named(dtype) else {
        return Ok(None);
    };
    let room = Array::new(dtype, &shape)?;
    room.into_python(py, Library::PyTorch).map(Some)
}

/// Where the numbers of a tensor are.
pub(super) struct Numbers {
    pub start: *const u8,
    /// Bytes from one number to the next along each axis, if there are gaps between them.
    pub strides: Option<Vec<isize>>,
}

// SAFETY: whoever makes these has the tensors for as long as they are used, and nobody writes to them through this.
unsafe impl Send for Numbers {}
// SAFETY: as above.
unsafe impl Sync for Numbers {}

impl Numbers {
    /// Those of a tensor of this type and shape.
    pub fn of(tensor: &Tensor, dtype: DType, shape: &[usize]) -> Numbers {
        let steps = steps_of(tensor);
        let has_gaps = !steps.is_empty() && !view::has_no_gaps(shape, steps, 1);
        Numbers {
            start: tensor.start(),
            strides: has_gaps.then(|| strides_of(tensor, dtype)),
        }
    }

    /// Copy those of this shape and size to where they lie side by side, from byte `first` on.
    ///
    /// # Safety
    /// They are still there, and the first byte and the last one belong to whole numbers.
    pub unsafe fn copy(&self, shape: &[usize], size: usize, first: usize, out: &mut [u8]) {
        // SAFETY: the caller promises it.
        unsafe {
            match &self.strides {
                Some(strides) => view::collect(self.start, shape, strides, size, first / size, out),
                None => out.copy_from_slice(std::slice::from_raw_parts(self.start.add(first), out.len())),
            }
        }
    }

    /// The addresses that a tensor of this shape uses, with numbers of this size. There are none if it is empty.
    pub fn span(&self, shape: &[usize], size: usize) -> Range<usize> {
        let start = self.start.addr();
        if shape.contains(&0) {
            return start..start;
        }
        let Some(strides) = &self.strides else {
            return start..start + shape.iter().product::<usize>() * size;
        };
        let ways = shape
            .iter()
            .zip(strides)
            .map(|(&side, step)| (side - 1) as isize * step);
        let (back, on) = ways.fold((0, 0), |(back, on), way| (back + way.min(0), on + way.max(0)));
        start.wrapping_add_signed(back)..start.wrapping_add_signed(on) + size
    }
}

/// Some tensors of PyTorch in the memory of the CPU, which are to be copied.
struct Samples<'py> {
    /// They keep the numbers until these are copied, whatever happens to the list of the caller.
    owners: Vec<Bound<'py, PyAny>>,
    looks: Looks,
}

impl<'py> Samples<'py> {
    /// `fits` hears of the type and the shape of each, and says whether it is of use. It is None if one is not, and also if
    /// one of them is no tensor in the memory of the CPU, or if somebody wants its gradients.
    fn of(tensors: &Bound<'py, PyList>, mut fits: impl FnMut(DType, &[i64]) -> bool) -> PyResult<Option<Samples<'py>>> {
        let Some(looks) = Looks::of(class_of_pytorch(tensors.py())?)? else {
            return Ok(None);
        };
        let mut owners = Vec::with_capacity(tensors.len());
        for tensor in tensors.iter() {
            if has_history(&tensor)? {
                return Ok(None);
            }
            let Some((found, dtype)) = looks.at(&tensor)? else {
                return Ok(None);
            };
            if !fits(dtype, shape_of(&found)) {
                return Ok(None);
            }
            owners.push(tensor);
        }
        Ok(Some(Samples { owners, looks }))
    }

    /// Where their numbers are now that there is room for them in `out`. Whoever has made that room can have changed
    /// the tensors, so nobody can know it before, and no other code of Python may run until they are copied.
    ///
    /// All tensors have this type, and `shape` gives the shape that each of them had before.
    fn numbers<'a>(&self, dtype: DType, shape: impl Fn(usize) -> &'a [usize], out: &[u8]) -> Result<Vec<Numbers>> {
        let out = out.as_ptr().addr()..out.as_ptr().addr() + out.len();
        let find = |(i, tensor)| {
            let shape = shape(i);
            let is_same = |(found, now): &(Tensor, DType)| {
                *now == dtype
                    && shape_of(found)
                        .iter()
                        .map(|&side| side as usize)
                        .eq(shape.iter().copied())
            };
            let (found, _) = self.looks.look(tensor).filter(is_same).ok_or_else(|| {
                let text = "room: whoever made it has changed one of the tensors that go into it";
                Error::Argument(text.into())
            })?;
            let numbers = Numbers::of(&found, dtype, shape);
            let span = numbers.span(shape, dtype.size());
            if span.start < out.end && out.start < span.end {
                let text = "room: this is memory of one of the tensors that go into it";
                return Err(Error::Argument(text.into()));
            }
            Ok(numbers)
        };
        self.owners.iter().enumerate().map(find).collect()
    }
}

pub(super) fn sides(shape: &[i64]) -> Vec<usize> {
    shape.iter().map(|&side| side as usize).collect()
}

/// Tensors of PyTorch that have the same type and shape, as the rows of a new one. They can be parts of others, such as
/// cutouts.
///
/// It is None if there is any reason to leave that to PyTorch: they are not all tensors of the same type and shape in the
/// memory of the CPU, somebody wants their gradients, or they are so few or small that PyTorch is quicker.
///
/// The new one lies where [`room_for`] says, or in memory of ours, which is used again. The first use of new memory takes
/// longer than the copy.
pub fn stack<'py>(
    tensors: &Bound<'py, PyList>,
    room: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let (py, count) = (tensors.py(), tensors.len());
    let mut kind: Option<(DType, Vec<i64>)> = None;
    let samples = Samples::of(tensors, |dtype, shape| {
        if let Some((first, of_first)) = &kind {
            return *first == dtype && of_first == shape;
        }
        let of_each = sides(shape).iter().product::<usize>() * dtype.size();
        kind = Some((dtype, shape.to_vec()));
        of_each >= SMALL && of_each.saturating_mul(count) >= FEW
    })?;
    let (Some(samples), Some((dtype, shape))) = (samples, kind) else {
        return Ok(None);
    };
    let shape = sides(&shape);
    let of_all = [&[count], &shape[..]].concat();
    make(py, room, dtype, &of_all, |out| {
        let numbers = samples.numbers(dtype, |_| &shape, out)?;
        fill(py, &numbers, &shape, dtype.size(), out)
    })
    .map(Some)
}

/// The same for tensors of different sizes. Each has as much room in the new one as the largest one needs, and behind its
/// numbers comes `gap`, which is a tensor of the same type with one number, or zeros.
pub fn pad<'py>(
    tensors: &Bound<'py, PyList>,
    gap: Option<&Bound<'py, PyAny>>,
    room: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = tensors.py();
    let (mut first, mut shapes) = (None, Vec::with_capacity(tensors.len()));
    let samples = Samples::of(tensors, |dtype, shape| {
        shapes.push(sides(shape));
        *first.get_or_insert((dtype, shape.len())) == (dtype, shape.len())
    })?;
    let (Some(samples), Some((dtype, _))) = (samples, first) else {
        return Ok(None);
    };
    let gap = gap.map(|gap| View::of_argument(gap, "gap")).transpose()?;
    // Whoever makes the room could change it as well.
    let gap = match &gap {
        Some(gap) if gap.dtype() != dtype || gap.shape() != [1] => return Ok(None),
        Some(gap) => Some(gap.native_bytes()?.to_vec()),
        None => None,
    };
    let of_all = largest(&shapes);
    let copy = |numbers: &Numbers, shape: &[usize], out: &mut [u8]| {
        let mut done = 0;
        let mut put = |out: &mut [u8]| {
            // SAFETY: PyTorch says that these numbers are there, and the parts end where numbers do.
            unsafe { numbers.copy(shape, dtype.size(), done, out) };
            done += out.len();
        };
        let mut fill = |out: &mut [u8]| match &gap {
            Some(gap) => out.chunks_exact_mut(gap.len()).for_each(|out| out.copy_from_slice(gap)),
            None => out.fill(0),
        };
        place(out, &of_all[1..], shape, &mut put, &mut fill);
    };
    make(py, room, dtype, &of_all, |out| {
        let numbers = samples.numbers(dtype, |i| &shapes[i], out)?;
        let samples = numbers.iter().zip(&shapes).collect();
        each(py, samples, out, |(numbers, shape), out| copy(numbers, shape, out))
    })
    .map(Some)
}

/// A tensor of PyTorch that marks what is no padding in one of [`pad`] or of any other source: True for the first so many
/// numbers along each axis of a room with this shape, for each of these sizes.
pub fn mark<'py>(
    py: Python<'py>,
    sizes: &[Vec<usize>],
    shape: &[usize],
    room: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let is_inside = |size: &Vec<usize>| size.len() == shape.len() && size.iter().zip(shape).all(|(a, b)| a <= b);
    if !sizes.iter().all(is_inside) {
        return Err(Error::Argument(format!("not all of these sizes fit into {shape:?}")).into());
    }
    let of_all = [&[sizes.len()], shape].concat();
    make(py, room, DType::Bool, &of_all, |out| {
        each(py, sizes.iter().collect(), out, |size, out| {
            place(out, shape, size, &mut |out| out.fill(1), &mut |out| out.fill(0));
        })
    })
}

/// The number of these shapes, and the longest side along each axis. All have the same number of axes.
fn largest(shapes: &[Vec<usize>]) -> Vec<usize> {
    let mut of_all = vec![0; 1 + shapes.first().map_or(0, Vec::len)];
    of_all[0] = shapes.len();
    for shape in shapes {
        of_all[1..]
            .iter_mut()
            .zip(shape)
            .for_each(|(most, &side)| *most = side.max(*most));
    }
    of_all
}

/// A tensor of PyTorch that `fill` has filled, where [`room_for`] says or in memory of ours.
fn make<'py>(
    py: Python<'py>,
    room: Option<&Bound<'py, PyAny>>,
    dtype: DType,
    shape: &[usize],
    fill: impl FnOnce(&mut [u8]) -> Result<()>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some((made, mut view)) = room_for(py, room, dtype, shape)? {
        fill(view.bytes_mut()?)?;
        return Ok(made);
    }
    let mut array = Array::new(dtype, shape)?;
    fill(array.bytes_mut())?;
    array.into_python(py, Library::PyTorch)
}

/// Give each of these its part of the output. All parts have the same size.
fn each<T: Send>(py: Python<'_>, all: Vec<T>, out: &mut [u8], work: impl Fn(T, &mut [u8]) + Sync) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    let is_large = out.len() >= LARGE;
    let of_each = out.len() / all.len();
    let parts = all.into_iter().zip(out.chunks_exact_mut(of_each));
    if !is_large {
        parts.for_each(|(one, out)| work(one, out));
        return Ok(());
    }
    let parts = parts.collect();
    py.detach(|| {
        pool::run_each(parts, pool::available(), |(one, out)| {
            work(one, out);
            Ok(())
        })
    })
}

/// Copy these numbers, one tensor after the other. All have this shape, and numbers of this size.
fn fill(py: Python<'_>, all: &[Numbers], shape: &[usize], size: usize, out: &mut [u8]) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    let of_each = out.len() / all.len();
    let is_long = out.len() >= LARGE && stores::pays(out);
    let copy = |from: usize, mut out: &mut [u8]| {
        let (mut at, mut skip) = (from / of_each, from % of_each);
        while !out.is_empty() {
            let (now, later) = out.split_at_mut((of_each - skip).min(out.len()));
            let numbers = &all[at];
            // SAFETY: PyTorch says that these numbers are there, and the parts end where numbers do.
            unsafe {
                match &numbers.strides {
                    Some(strides) => view::collect(numbers.start, shape, strides, size, skip / size, now),
                    None => {
                        let from = std::slice::from_raw_parts(numbers.start.add(skip), now.len());
                        if is_long && now.len() >= PART {
                            stores::copy(from, now);
                        } else {
                            now.copy_from_slice(from);
                        }
                    }
                }
            }
            (out, at, skip) = (later, at + 1, 0);
        }
    };
    if out.len() < LARGE {
        copy(0, out);
        return Ok(());
    }
    py.detach(|| {
        let parts = out.chunks_mut(PART).enumerate();
        let parts = parts.map(|(i, out)| (i * PART, out)).collect();
        pool::run_each(parts, pool::available(), |(from, out)| {
            copy(from, out);
            Ok(())
        })
    })
}

/// Some rows of a table, whose columns are tensors of PyTorch. The table can come in several parts, one after the other,
/// each a list with the same columns. As in Python, a negative number counts from the end, and it is an `IndexError` if
/// there is no such row.
///
/// It is None if there is any reason to leave that to PyTorch: a column is not in the memory of the CPU, somebody wants
/// gradients, the parts do not fit together, there are no columns, or `rows` is neither a list of whole numbers nor a
/// tensor with one axis of `int64`.
pub fn take<'py>(
    parts: &[Vec<Bound<'py, PyAny>>],
    rows: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let py = rows.py();
    let Some(columns) = parts.first().map(Vec::len).filter(|&columns| columns > 0) else {
        return Ok(None);
    };
    let Some(looks) = Looks::of(class_of_pytorch(py)?)? else {
        return Ok(None);
    };
    // This can run code of Python, which could change the columns, so it comes before the first look at them.
    let view = match rows.cast::<PyList>() {
        Ok(_) => None,
        Err(_) => View::of(rows).ok(),
    };
    // Where each part begins, and the last one ends.
    let mut starts = vec![0];
    let mut table: Vec<Column> = Vec::with_capacity(columns);
    for part in parts {
        if part.len() != columns {
            return Ok(None);
        }
        let mut count = None;
        for (i, tensor) in part.iter().enumerate() {
            if has_history(tensor)? {
                return Ok(None);
            }
            let Some((found, dtype)) = looks.at(tensor)? else {
                return Ok(None);
            };
            let Some((&n, row)) = shape_of(&found).split_first() else {
                return Ok(None);
            };
            let row: Vec<usize> = row.iter().map(|&side| side as usize).collect();
            let of_row = dtype.size() * row.iter().product::<usize>();
            let strides = strides_of(&found, dtype);
            let (step, has_gaps) = match strides.split_first() {
                Some((&step, strides)) => (step, !view::has_no_gaps(&row, strides, dtype.size())),
                None => (of_row as isize, false),
            };
            if has_gaps || *count.get_or_insert(n as usize) != n as usize {
                return Ok(None);
            }
            let place = (found.start().cast_const(), step);
            match table.get_mut(i) {
                None => table.push(Column {
                    dtype,
                    row,
                    of_row,
                    places: vec![place],
                }),
                Some(column) if (column.dtype, &column.row) == (dtype, &row) => column.places.push(place),
                Some(_) => return Ok(None),
            }
        }
        starts.push(starts.last().unwrap_or(&0) + count.unwrap_or(0));
    }
    let Some(rows) = numbers_of(rows, view.as_ref(), *starts.last().unwrap_or(&0))? else {
        return Ok(None);
    };
    // The caller has the tensors, and so their numbers.
    let bytes = table.iter().map(|column| column.of_row * rows.len()).sum::<usize>();
    let gather = || gather(&table, &starts, &rows, bytes >= LARGE);
    let made = if bytes < LARGE { gather() } else { py.detach(gather) }?;
    let made = made.into_iter().map(|array| array.into_python(py, Library::PyTorch));
    made.collect::<PyResult<Vec<_>>>().map(Some)
}

/// These rows of a tensor of PyTorch, from `first` on, as tensors of their own. They are copies, in memory that is used again
/// after the last one of them is gone.
///
/// It is None if there is any reason to leave that to PyTorch: the tensor is not in the memory of the CPU, somebody wants its
/// gradients, or it has gaps or fewer rows.
pub fn split<'py>(tensor: &Bound<'py, PyAny>, first: usize, count: usize) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let py = tensor.py();
    let Some(looks) = Looks::of(class_of_pytorch(py)?)? else {
        return Ok(None);
    };
    if has_history(tensor)? {
        return Ok(None);
    }
    let Some((found, dtype)) = looks.at(tensor)? else {
        return Ok(None);
    };
    let shape: Vec<usize> = shape_of(&found).iter().map(|&side| side as usize).collect();
    let strides = strides_of(&found, dtype);
    let has_gaps = !strides.is_empty() && !view::has_no_gaps(&shape, &strides, dtype.size());
    let Some((&rows, row)) = shape.split_first().filter(|_| !has_gaps) else {
        return Ok(None);
    };
    if first > rows || count > rows - first {
        return Ok(None);
    }
    let of_row = dtype.size() * row.iter().product::<usize>();
    let mut array = Array::new(dtype, &[&[count], row].concat())?;
    let out = array.bytes_mut();
    if !out.is_empty() {
        // SAFETY: PyTorch says that these numbers are there, and nobody else does anything before they are copied.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(found.start().add(first * of_row), out.len()) });
    }
    let rows = array
        .into_rows()
        .into_iter()
        .map(|row| row.into_python(py, Library::PyTorch));
    rows.collect::<PyResult<Vec<_>>>().map(Some)
}

/// Rows of a table with so many, or None if they are given in another way than [`take`] knows. They are in a list or in
/// the memory of a tensor.
fn numbers_of(rows: &Bound<'_, PyAny>, view: Option<&View>, count: usize) -> PyResult<Option<Vec<usize>>> {
    // Anything that has no room in 64 bits is out of range, too.
    let place = |row: Option<i64>| {
        let from_end = |row: i64| {
            if row < 0 {
                row.checked_add(count as i64)
            } else {
                Some(row)
            }
        };
        let row = row.and_then(from_end).and_then(|row| usize::try_from(row).ok());
        row.filter(|&row| row < count)
    };
    let missing = |row: &dyn std::fmt::Display| {
        let text = format!("index {row} out of range for {count} rows");
        PyIndexError::new_err(text)
    };
    let Ok(list) = rows.cast::<PyList>() else {
        let view = view.filter(|view| view.shape().len() == 1);
        let Some(rows) = view.and_then(|view| view.numbers::<i64>().ok()) else {
            return Ok(None);
        };
        let places = rows.iter().map(|&row| place(Some(row)).ok_or_else(|| missing(&row)));
        return places.collect::<PyResult<_>>().map(Some);
    };
    let mut places = Vec::with_capacity(list.len());
    for row in list.iter() {
        if !row.is_exact_instance_of::<PyInt>() {
            return Ok(None);
        }
        places.push(place(row.extract().ok()).ok_or_else(|| missing(&row))?);
    }
    Ok(Some(places))
}

/// A column, whose rows have no gaps in them.
struct Column {
    dtype: DType,
    /// The shape of a row.
    row: Vec<usize>,
    of_row: usize,
    /// Where each part of the table has it, and the bytes from one row to the next.
    places: Vec<(*const u8, isize)>,
}

// SAFETY: whoever makes one has the tensors for as long as it is used, and nobody writes to them through this.
unsafe impl Sync for Column {}

/// These rows of all columns. Every part of the table begins at one of the `starts`, and the last one ends there.
fn gather(table: &[Column], starts: &[usize], rows: &[usize], is_large: bool) -> Result<Vec<Array>> {
    let of_rows = |column: &Column| Array::new(column.dtype, &[&[rows.len()], &column.row[..]].concat());
    let mut arrays = table.iter().map(of_rows).collect::<Result<Vec<_>>>()?;
    let is_run = starts.len() == 2 && rows.windows(2).all(|two| two[1] == two[0] + 1);
    let copy = |column: &Column, rows: &[usize], out: &mut [u8]| {
        let (start, step) = column.places[0];
        if is_run && step == column.of_row as isize {
            // SAFETY: the column has all these rows without gaps between them.
            let from = unsafe { std::slice::from_raw_parts(start.add(rows[0] * column.of_row), out.len()) };
            out.copy_from_slice(from);
        } else {
            column.pick(starts, rows, out);
        }
    };
    let mut all: Vec<_> = table
        .iter()
        .zip(&mut arrays)
        .map(|(column, array)| (column, array.bytes_mut()))
        .collect();
    all.retain(|(_, out)| !out.is_empty());
    if !is_large {
        all.into_iter().for_each(|(column, out)| copy(column, rows, out));
        return Ok(arrays);
    }
    let parts = all.into_iter().flat_map(|(column, out)| {
        let at_once = (PART / column.of_row).max(1);
        let parts = rows.chunks(at_once).zip(out.chunks_mut(at_once * column.of_row));
        parts.map(move |(rows, out)| (column, rows, out))
    });
    pool::run_each(parts.collect(), pool::available(), |(column, rows, out)| {
        copy(column, rows, out);
        Ok::<_, Error>(())
    })?;
    Ok(arrays)
}

impl Column {
    /// Copy rows from anywhere.
    fn pick(&self, starts: &[usize], rows: &[usize], out: &mut [u8]) {
        let find = |row: usize, part: &mut usize| {
            // Many rows after each other are often in the same part.
            if !(starts[*part]..starts[*part + 1]).contains(&row) {
                *part = starts.partition_point(|&start| start <= row) - 1;
            }
            let (start, step) = self.places[*part];
            start.wrapping_offset((row - starts[*part]) as isize * step)
        };
        let is_near = starts[starts.len() - 1] * self.of_row <= NEAR;
        let (mut now, mut later) = (0, 0);
        for (i, (&row, out)) in rows.iter().zip(out.chunks_exact_mut(self.of_row)).enumerate() {
            if !is_near && let Some(&row) = rows.get(i + AHEAD) {
                // SAFETY: the column has this row, and PyTorch says that its numbers are there.
                stores::prefetch(unsafe { std::slice::from_raw_parts(find(row, &mut later), self.of_row.min(LINES)) });
            }
            // SAFETY: as above.
            unsafe { view::copy(find(row, &mut now), out) };
        }
    }
}
