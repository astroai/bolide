//! What somebody writes between brackets: numbers, slices, and lists, tensors or masks. All of it is as in NumPy and
//! PyTorch, or it is an error.

use pyo3::exceptions::{PyIndexError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PyInt, PyList, PySequence, PySlice, PyTuple};

use super::View;
pub use crate::index::{Pick, Selection, Span, repeated};
use crate::{DType, intern};

/// What `key` wants of every axis of an array with these sides. It is a tuple, or the only thing in the brackets. An
/// ellipsis stands for all axes that nobody names, and without one, they are the last ones.
pub fn picks(key: &Bound<'_, PyAny>, lens: &[u64]) -> PyResult<Vec<Pick>> {
    let named: Vec<_> = match key.cast::<PyTuple>() {
        Ok(items) => items.iter().collect(),
        Err(_) => vec![key.clone()],
    };
    let mut gaps = (0..named.len()).filter(|&i| named[i].is_instance_of::<PyEllipsis>());
    let gap = gaps.next();
    if gaps.next().is_some() {
        return Err(PyIndexError::new_err("an index can have one ellipsis"));
    }
    let count = named.len() - usize::from(gap.is_some());
    let Some(missing) = lens.len().checked_sub(count) else {
        let text = format!("the index has {count} axes, and the array has {}", lens.len());
        return Err(PyIndexError::new_err(text));
    };
    let gap = gap.unwrap_or(count);
    let of_axis = |(axis, &len): (usize, &u64)| match axis {
        _ if axis < gap => pick(&named[axis], len, axis),
        _ if axis < gap + missing => Ok(Pick::Span(Span::all(len))),
        _ => pick(&named[axis - missing + 1], len, axis),
    };
    lens.iter().enumerate().map(of_axis).collect()
}

/// What `object` wants of an axis of this length. Errors say which axis it is.
///
/// A tensor with one number is a list if it has an axis. PyTorch takes it for a number, and then a result has an axis
/// less just because a batch is small.
pub fn pick(object: &Bound<'_, PyAny>, len: u64, axis: usize) -> PyResult<Pick> {
    if let Ok(slice) = object.cast::<PySlice>() {
        let Ok(most) = isize::try_from(len) else {
            let text = format!("axis {axis} has the length {len}, which is too long for a slice");
            return Err(PyIndexError::new_err(text));
        };
        let range = slice.indices(most)?;
        if range.step < 1 {
            return Err(PyValueError::new_err(
                "the step of a slice has to be positive. Slices that go backwards are not supported, as in PyTorch",
            ));
        }
        return Ok(Pick::Span(Span {
            start: range.start as u64,
            count: range.slicelength,
            step: range.step as u64,
        }));
    }
    if let Some(number) = whole(object)? {
        return inside(number, len, axis).map(Pick::Number);
    }
    let numbers = match several(object)? {
        (Several::Numbers(numbers), 1) => numbers,
        (Several::Mask(mask), 1) if mask.len() as u64 == len => {
            let wanted = (0..).zip(mask).filter(|(_, is_wanted)| *is_wanted);
            return Ok(Pick::List(wanted.map(|(place, _)| place).collect()));
        }
        (Several::Mask(mask), 1) => {
            let text = format!(
                "the mask for axis {axis} has {} entries, and the axis has {len}",
                mask.len()
            );
            return Err(PyIndexError::new_err(text));
        }
        (_, axes) => {
            let text = format!("a list or a tensor in an index has one axis, and not {axes}");
            return Err(PyIndexError::new_err(text));
        }
    };
    let places = numbers.into_iter().map(|number| inside(number, len, axis));
    places.collect::<PyResult<_>>().map(Pick::List)
}

/// Whole numbers in a tensor, a list, or a list with a list for each row, and the sides of all that. The numbers of a
/// row follow each other.
pub fn numbers(object: &Bound<'_, PyAny>) -> PyResult<(Vec<i64>, Vec<usize>)> {
    if let Some(view) = tensor(object)? {
        return match values(&view)? {
            Several::Numbers(numbers) => Ok((numbers, view.shape().to_vec())),
            Several::Mask(_) => Err(wrong()),
        };
    }
    let items = items(object)?;
    let Some(first) = items.first() else {
        return Ok((vec![], vec![0]));
    };
    if whole(first)?.is_some() {
        let numbers = all_whole(&items)?;
        let shape = vec![numbers.len()];
        return Ok((numbers, shape));
    }
    let (mut all, mut len) = (vec![], None);
    for row in &items {
        let (Several::Numbers(numbers), 1) = several(row)? else {
            return Err(wrong());
        };
        if *len.get_or_insert(numbers.len()) != numbers.len() {
            return Err(PyValueError::new_err("all rows of a list have the same length"));
        }
        all.extend(numbers);
    }
    Ok((all, vec![items.len(), len.unwrap_or(0)]))
}

impl Selection {
    /// What `key` wants of an array with these sides, as [`picks`] says. It can have one list, with only numbers in
    /// front of it.
    pub fn of(key: &Bound<'_, PyAny>, lens: &[u64]) -> PyResult<Selection> {
        Selection::new(picks(key, lens)?).ok_or_else(|| {
            PyIndexError::new_err(
                "an index can have one list, with only numbers in front of it. Read more, and use the list after that",
            )
        })
    }

    /// Boxes of the same size. Each row of `starts` has the first place of one on the first axes of an array with these
    /// sides. `size` is for the last ones of these axes, and of those before them, a box has a single place. It has all
    /// of the axes that `starts` does not name.
    pub fn crops(starts: &Bound<'_, PyAny>, size: &[usize], lens: &[u64]) -> PyResult<Selection> {
        let (starts, sides) = numbers(starts)?;
        let axes = match sides[..] {
            // Nobody can say on how many axes there is no box.
            [0] => size.len(),
            [_] => 1,
            [_, axes] => axes,
            _ => return Err(PyValueError::new_err("starts has a row for each box")),
        };
        if axes == 0 || axes > lens.len() || size.len() > axes {
            return Err(PyValueError::new_err(format!(
                "a start on {axes} axes and a size of {} do not fit an array with {} axes",
                size.len(),
                lens.len()
            )));
        }
        let (named, whole) = lens.split_at(axes);
        let single = axes - size.len();
        let on_axis = |axis: usize, start: i64| {
            let (len, count) = (named[axis], if axis < single { 1 } else { size[axis - single] });
            if axis < single {
                let start = inside(start, len, axis)?;
                return Ok(Span { start, count, step: 1 });
            }
            let place = u64::try_from(start).ok();
            let place = place.filter(|place| place.checked_add(count as u64).is_some_and(|end| end <= len));
            let place = place.ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "a box from {start} on with the length {count} leaves axis {axis}, which has the length {len}"
                ))
            });
            Ok(Span {
                start: place?,
                count,
                step: 1,
            })
        };
        let of_row = |row: &[i64]| {
            let named = row.iter().enumerate().map(|(axis, &start)| on_axis(axis, start));
            named.chain(whole.iter().map(|&len| Ok(Span::all(len)))).collect()
        };
        let boxes = starts.chunks_exact(axes).map(of_row).collect::<PyResult<Vec<_>>>()?;
        let mut shape = vec![boxes.len()];
        shape.extend(size);
        shape.extend(whole.iter().map(|&len| len as usize));
        Ok(Selection { boxes, shape })
    }
}

fn wrong() -> PyErr {
    PyTypeError::new_err("an index has numbers, slices, and lists or tensors of numbers")
}

fn too_large() -> PyErr {
    PyIndexError::new_err("a number of the index is too large")
}

/// The place that a number stands for, which counts from the end if it is negative.
fn inside(number: i64, len: u64, axis: usize) -> PyResult<u64> {
    let place = match number {
        0.. => Some(number.cast_unsigned()),
        _ => len.checked_add_signed(number),
    };
    place
        .filter(|&place| place < len)
        .ok_or_else(|| PyIndexError::new_err(format!("{number} is not on axis {axis}, which has the length {len}")))
}

/// A whole number, or None if it is something with several of them.
fn whole(object: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    // Nearly all of them are these, and a list can have very many.
    if object.is_exact_instance_of::<PyInt>() {
        return object.extract().map(Some).map_err(|_| too_large());
    }
    if object.is_none() || object.is_instance_of::<PyBool>() {
        return Err(wrong());
    }
    if object.is_instance_of::<PyList>() {
        return Ok(None);
    }
    let axes = object.getattr_opt(intern!(object.py(), "ndim"))?;
    match axes.map(|axes| axes.extract::<usize>()).transpose()? {
        Some(1..) => Ok(None),
        Some(0) => match object.extract() {
            // For Python, a tensor that is true is the number 1.
            Ok(0 | 1) if View::fetch(object).is_ok_and(|view| view.dtype() == DType::Bool) => Err(wrong()),
            Ok(number) => Ok(Some(number)),
            Err(error) if error.is_instance_of::<PyOverflowError>(object.py()) => Err(too_large()),
            Err(_) => Err(wrong()),
        },
        None => Ok(object.extract().ok()),
    }
}

/// What a list or a tensor has.
enum Several {
    /// Whether each place is wanted.
    Mask(Vec<bool>),
    Numbers(Vec<i64>),
}

/// All of a list or a tensor, and how many axes it has.
fn several(object: &Bound<'_, PyAny>) -> PyResult<(Several, usize)> {
    if let Some(view) = tensor(object)? {
        return Ok((values(&view)?, view.shape().len()));
    }
    let items = items(object)?;
    // For Python, `True` is a number as well.
    let is_mask = items.first().is_some_and(|item| item.extract::<bool>().is_ok());
    let found = if is_mask {
        let mask = items.iter().map(|item| item.extract().map_err(|_| wrong()));
        Several::Mask(mask.collect::<PyResult<_>>()?)
    } else {
        Several::Numbers(all_whole(&items)?)
    };
    Ok((found, 1))
}

fn all_whole(items: &[Bound<'_, PyAny>]) -> PyResult<Vec<i64>> {
    items.iter().map(|item| whole(item)?.ok_or_else(wrong)).collect()
}

/// The memory of a tensor, wherever it is, or None if this is none.
fn tensor(object: &Bound<'_, PyAny>) -> PyResult<Option<View>> {
    if object.is_instance_of::<PyList>() {
        return Ok(None);
    }
    match View::fetch(object) {
        Err(error) if error.is_instance_of::<PyTypeError>(object.py()) => Ok(None),
        answer => answer.map(Some),
    }
}

/// What is in a list, a tuple, a range, or a column of a table.
fn items<'py>(object: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let list = match object.getattr_opt(intern!(object.py(), "tolist"))? {
        Some(tolist) => tolist.call0()?,
        None => object.clone(),
    };
    let items = list.cast::<PySequence>().map_err(|_| wrong())?;
    items.try_iter().map_err(|_| wrong())?.collect()
}

fn values(view: &View) -> PyResult<Several> {
    let size = view.dtype().size();
    let mut bytes = vec![0; view.shape().iter().product::<usize>() * size];
    view.copy_to(&mut bytes);
    if view.is_swapped() {
        bytes.chunks_exact_mut(size).for_each(<[u8]>::reverse);
    }
    let numbers = match view.dtype() {
        DType::Bool => return Ok(Several::Mask(bytes.iter().map(|&byte| byte != 0).collect())),
        DType::Int64 => each(&bytes, i64::from_ne_bytes),
        DType::Int32 => each(&bytes, |bytes| i32::from_ne_bytes(bytes).into()),
        DType::Int16 => each(&bytes, |bytes| i16::from_ne_bytes(bytes).into()),
        DType::Int8 => each(&bytes, |bytes| i8::from_ne_bytes(bytes).into()),
        DType::UInt64 => {
            let numbers = each(&bytes, |bytes| i64::try_from(u64::from_ne_bytes(bytes)));
            numbers.into_iter().collect::<Result<_, _>>().map_err(|_| too_large())?
        }
        DType::UInt32 => each(&bytes, |bytes| u32::from_ne_bytes(bytes).into()),
        DType::UInt16 => each(&bytes, |bytes| u16::from_ne_bytes(bytes).into()),
        DType::UInt8 => bytes.into_iter().map(i64::from).collect(),
        // A tensor of nothing has the type that its library has for numbers with a point.
        _ if bytes.is_empty() => vec![],
        dtype => {
            let text = format!("an index has whole numbers or booleans, and not {}", dtype.name());
            return Err(PyTypeError::new_err(text));
        }
    };
    Ok(Several::Numbers(numbers))
}

fn each<const N: usize, T>(bytes: &[u8], number: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks::<N>().0.iter().map(|&bytes| number(bytes)).collect()
}
