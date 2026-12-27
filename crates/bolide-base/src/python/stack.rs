//! Many tensors as one, and some rows of many tensors: what a training loader does with its samples.

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyTuple, PyType};
use pyo3::{ffi, intern};

use super::dlpack::{self, Exchange, Tensor};
use super::view::{self, View};
use super::{Library, function};
use crate::{Array, DType, Error, Result, pool, stores};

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
pub(super) struct Looks<'py> {
    class: Bound<'py, PyType>,
    look: unsafe extern "C" fn(*mut ffi::PyObject, *mut Tensor) -> std::ffi::c_int,
    /// PyTorch can keep signs in a flag, and DLPack does not tell.
    is_neg: Option<Bound<'py, PyAny>>,
    is_conj: Option<Bound<'py, PyAny>>,
}

impl<'py> Looks<'py> {
    /// For tensors of this class. It is None if their library has no function in C to look at them.
    pub(super) fn of(class: Bound<'py, PyType>) -> PyResult<Option<Looks<'py>>> {
        let py = class.py();
        let Some(look) = Exchange::of(&class)?.and_then(|exchange| exchange.look) else {
            return Ok(None);
        };
        let is_neg = class.getattr_opt(intern!(py, "is_neg"))?;
        let is_conj = class.getattr_opt(intern!(py, "is_conj"))?;
        Ok(Some(Looks {
            class,
            look,
            is_neg,
            is_conj,
        }))
    }

    /// Where the numbers of a tensor are, and of which type. It is None if the tensor is of another class or on another
    /// device, if a flag changes what its numbers mean, or if they are nowhere in memory.
    pub(super) fn at(&self, object: &Bound<'py, PyAny>) -> PyResult<Option<(Tensor, DType)>> {
        let has = |flag: &Option<Bound<'py, PyAny>>| match flag {
            Some(flag) => flag.call1((object,))?.is_truthy(),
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

    fn look(&self, object: &Bound<'py, PyAny>) -> Option<(Tensor, DType)> {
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
fn shape_of(tensor: &Tensor) -> &[i64] {
    // SAFETY: there is an entry for every axis, and whoever looks at a tensor has it.
    unsafe { view::list(tensor.shape, tensor.ndim as usize) }
}

/// Bytes from one number to the next along each axis. There are none if the library says that there are no gaps.
fn strides_of(tensor: &Tensor, dtype: DType) -> Vec<isize> {
    // SAFETY: as above, and it is null if there are none.
    let steps = unsafe { view::list(tensor.strides, tensor.ndim as usize) };
    steps
        .iter()
        .map(|&step| step as isize * dtype.size() as isize)
        .collect()
}

/// Whether PyTorch would have to know how a result came about. What we make has no history.
fn has_history(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let answer = object.getattr_opt(intern!(object.py(), "requires_grad"))?;
    Ok(answer.is_some_and(|answer| answer.is_truthy().unwrap_or(true)))
}

fn class_of_pytorch(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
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
    let view = View::of(&made)?;
    if (view.dtype(), view.shape()) != (dtype, shape) {
        let what = format!("room has to give {} of the shape {sides}", dtype.name());
        return Err(Error::Argument(what).into());
    }
    Ok(Some((made, view)))
}

/// The numbers of one of many tensors of the same shape.
struct Numbers {
    start: *const u8,
    /// Bytes from one number to the next along each axis, if there are gaps between them.
    strides: Option<Vec<isize>>,
}

// SAFETY: whoever makes these has the tensors for as long as they are used, and nobody writes to them through this.
unsafe impl Send for Numbers {}
// SAFETY: as above.
unsafe impl Sync for Numbers {}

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
    let py = tensors.py();
    let Some(looks) = Looks::of(class_of_pytorch(py)?)? else {
        return Ok(None);
    };
    let mut kind: Option<(DType, Vec<i64>)> = None;
    // The first list keeps the numbers of the second until they are copied, whatever happens to the list of the caller.
    let (mut owners, mut numbers) = (Vec::with_capacity(tensors.len()), Vec::with_capacity(tensors.len()));
    for tensor in tensors.iter() {
        if has_history(&tensor)? {
            return Ok(None);
        }
        let Some((found, dtype)) = looks.at(&tensor)? else {
            return Ok(None);
        };
        let sides = shape_of(&found);
        let of_each = sides.iter().map(|&side| side as usize).product::<usize>() * dtype.size();
        if of_each < SMALL || of_each.saturating_mul(tensors.len()) < FEW {
            return Ok(None);
        }
        let (first, shape) = kind.get_or_insert_with(|| (dtype, sides.to_vec()));
        if *first != dtype || shape != sides {
            return Ok(None);
        }
        let strides = strides_of(&found, dtype);
        numbers.push(Numbers {
            start: found.start(),
            strides: (!strides.is_empty()).then_some(strides),
        });
        owners.push(tensor);
    }
    let Some((dtype, shape)) = kind else { return Ok(None) };
    let shape: Vec<usize> = shape.iter().map(|&side| side as usize).collect();
    for numbers in &mut numbers {
        let has_gaps = |strides: &mut Vec<isize>| !view::has_no_gaps(&shape, strides, dtype.size());
        numbers.strides = numbers.strides.take_if(has_gaps);
    }
    let of_all = [&[numbers.len()], &shape[..]].concat();
    if let Some((made, mut view)) = room_for(py, room, dtype, &of_all)? {
        fill(py, &numbers, &shape, dtype.size(), view.bytes_mut()?)?;
        return Ok(Some(made));
    }
    let mut array = Array::new(dtype, &of_all)?;
    fill(py, &numbers, &shape, dtype.size(), array.bytes_mut())?;
    array.into_python(py, Library::PyTorch).map(Some)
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
/// gradients, the parts do not fit together, there are no columns, or `rows` has something else than whole numbers.
pub fn take<'py>(
    parts: &[Vec<Bound<'py, PyAny>>],
    rows: &Bound<'py, PyList>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let py = rows.py();
    let Some(columns) = parts.first().map(Vec::len).filter(|&columns| columns > 0) else {
        return Ok(None);
    };
    let Some(looks) = Looks::of(class_of_pytorch(py)?)? else {
        return Ok(None);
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
    let Some(rows) = numbers_of(rows, *starts.last().unwrap_or(&0))? else {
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

/// Rows of a table with so many, or None if these are not all plain integers of Python.
fn numbers_of(rows: &Bound<'_, PyList>, count: usize) -> PyResult<Option<Vec<usize>>> {
    let mut numbers = Vec::with_capacity(rows.len());
    for row in rows.iter() {
        if !row.is_exact_instance_of::<PyInt>() {
            return Ok(None);
        }
        // Anything that has no room in 64 bits is out of range, too.
        let from_end = |row: i64| if row < 0 { row + count as i64 } else { row };
        let number = row.extract().ok().and_then(|row| usize::try_from(from_end(row)).ok());
        let Some(number) = number.filter(|&number| number < count) else {
            let text = format!("index {row} out of range for {count} rows");
            return Err(PyIndexError::new_err(text));
        };
        numbers.push(number);
    }
    Ok(Some(numbers))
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
