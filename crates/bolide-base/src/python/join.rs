//! Many small tensors as one.

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyList;

use super::dlpack::{self, Exchange, Tensor};
use crate::{Array, DType};

/// The numbers of all tensors in a list, one after the other, and where each tensor begins and the last one ends.
///
/// It is None if there is any reason to look at the tensors one by one: they have more than one axis, are not all of one
/// class or type of real numbers, are not in the memory of the CPU, or their library has no functions in C to look at
/// them.
pub fn join(tensors: &Bound<'_, PyList>) -> PyResult<Option<(Array, Array)>> {
    let py = tensors.py();
    let Some(first) = tensors.iter().next() else {
        return Ok(None);
    };
    let class = first.get_type();
    let Some(look) = Exchange::of(&class)?.and_then(|exchange| exchange.look) else {
        return Ok(None);
    };
    // PyTorch can keep signs in a flag, and DLPack does not tell.
    let has_flag = class.getattr_opt(intern!(py, "is_neg"))?;
    let (mut bytes, mut starts) = (Vec::new(), Vec::with_capacity(tensors.len() + 1));
    let mut all: Option<DType> = None;
    starts.push(0);
    for object in tensors.iter() {
        if !object.get_type().is(&class) {
            return Ok(None);
        }
        if let Some(has_flag) = &has_flag
            && has_flag.call1((&object,))?.is_truthy()?
        {
            return Ok(None);
        }
        let mut tensor = Tensor::nothing();
        // SAFETY: this is the function for exactly this type, and nobody else does anything before the copy is made.
        if unsafe { look(object.as_ptr(), &mut tensor) } != 0 {
            drop(PyErr::take(py));
            return Ok(None);
        }
        let dtype = tensor.dtype.dtype();
        // Complex numbers can have one more flag.
        let dtype = dtype.filter(|&dtype| dtype.unit() == dtype.size() && *all.get_or_insert(dtype) == dtype);
        let (Some(dtype), 1, dlpack::CPU) = (dtype, tensor.ndim, tensor.device[0]) else {
            return Ok(None);
        };
        // SAFETY: there is one axis, and strides are missing if there are no gaps.
        let (count, step) = unsafe { (*tensor.shape, tensor.strides.as_ref().map_or(1, |&step| step)) };
        let (count, size) = (count as usize, dtype.size());
        if count > 0 {
            if tensor.data.is_null() {
                return Ok(None);
            }
            let from = tensor.data.cast::<u8>().wrapping_add(tensor.byte_offset as usize);
            let mut add = |from: *const u8, size: usize| {
                // SAFETY: the library says that these numbers are there.
                bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(from, size) });
            };
            if step == 1 || count == 1 {
                add(from, count * size);
            } else {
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
