//! Many small tensors as one.

use pyo3::prelude::*;
use pyo3::types::PyList;

use super::stack::Looks;
use crate::{Array, DType};

/// The numbers of all tensors in a list, one after the other, and where each tensor begins and the last one ends.
///
/// It is None if there is any reason to look at the tensors one by one: they have more than one axis, are not all of
/// one class or type of real numbers, are not in the memory of the CPU, or their library has no functions in C to look
/// at them.
pub fn join(tensors: &Bound<'_, PyList>) -> PyResult<Option<(Array, Array)>> {
    let Some(first) = tensors.iter().next() else {
        return Ok(None);
    };
    let Some(looks) = Looks::of(first.get_type())? else {
        return Ok(None);
    };
    let (mut bytes, mut starts) = (Vec::new(), Vec::with_capacity(tensors.len() + 1));
    let mut all: Option<DType> = None;
    starts.push(0);
    for object in tensors.iter() {
        let found = looks.at(&object)?;
        let found = found.filter(|(_, dtype)| dtype.unit() == dtype.size() && *all.get_or_insert(*dtype) == *dtype);
        let Some((tensor, dtype)) = found.filter(|(tensor, _)| tensor.ndim == 1) else {
            return Ok(None);
        };
        // SAFETY: there is one axis, and strides are missing if there are no gaps.
        let (count, step) = unsafe { (*tensor.shape, tensor.strides.as_ref().map_or(1, |&step| step)) };
        let (count, size, from) = (count as usize, dtype.size(), tensor.start());
        let mut add = |from: *const u8, size: usize| {
            // SAFETY: the library says that these numbers are there, and nobody else does anything before they are
            // copied.
            bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(from, size) });
        };
        match count {
            0 => (),
            _ if step == 1 || count == 1 => add(from, count * size),
            _ => {
                let step = step as isize * size as isize;
                (0..count as isize).for_each(|i| add(from.wrapping_offset(i * step), size));
            }
        }
        starts.push((bytes.len() / size) as i64);
    }
    let Some(dtype) = all else { return Ok(None) };
    let count = bytes.len() / dtype.size();
    let mut values = Array::new(dtype, &[count])?;
    values.bytes_mut().copy_from_slice(&bytes);
    Ok(Some((values, Array::of(&starts, &[starts.len()])?)))
}
