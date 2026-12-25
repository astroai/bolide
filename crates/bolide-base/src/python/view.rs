//! Tensors of the caller, to read from and to write into.

use std::ffi::{CStr, c_void};

use pyo3::exceptions::{PyBufferError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::{ffi, intern};

use super::dlpack::{self, Managed, Versioned};
use crate::{DType, Element, Error, Result};

/// The memory of a tensor of PyTorch, JAX or NumPy, or of any other object that has the buffer protocol or DLPack. It
/// stays there as long as this exists.
///
/// Python code can change these numbers while Rust reads them, because another thread may run when this one lets it. Then
/// some of the numbers are the old ones and some the new ones, as in every library that works this way.
pub struct View {
    start: *mut u8,
    dtype: DType,
    shape: Vec<usize>,
    /// Bytes from one number to the next along each axis.
    strides: Vec<isize>,
    is_read_only: bool,
    is_swapped: bool,
    _owner: Owner,
}

// SAFETY: the owner keeps the memory, and is only given back with Python attached.
unsafe impl Send for View {}
// SAFETY: as above.
unsafe impl Sync for View {}

enum Owner {
    Buffer(Box<ffi::Py_buffer>),
    Old(*mut Managed),
    New(*mut Versioned),
}

impl Drop for Owner {
    fn drop(&mut self) {
        // SAFETY: each of these was handed to us, and is given back once.
        Python::attach(|_| unsafe {
            match self {
                Owner::Buffer(buffer) => ffi::PyBuffer_Release(&mut **buffer),
                Owner::Old(managed) => {
                    if let Some(deleter) = (**managed).deleter {
                        deleter(*managed);
                    }
                }
                Owner::New(managed) => {
                    if let Some(deleter) = (**managed).deleter {
                        deleter(*managed);
                    }
                }
            }
        });
    }
}

impl View {
    /// The memory of an object. It is a `TypeError` if it has none that we know how to read, and a `BufferError` if it
    /// is on another device.
    pub fn of(object: &Bound<'_, PyAny>) -> PyResult<View> {
        // SAFETY: this only asks for the type of an object.
        if unsafe { ffi::PyObject_CheckBuffer(object.as_ptr()) } == 1 {
            match View::of_buffer(object) {
                // That protocol has no bfloat16, but JAX has.
                Err(error) if error.is_instance_of::<PyBufferError>(object.py()) => {}
                answer => return answer,
            }
        }
        View::of_dlpack(object)
    }

    fn of_buffer(object: &Bound<'_, PyAny>) -> PyResult<View> {
        let mut buffer = Box::new(ffi::Py_buffer::new());
        // SAFETY: Python fills the struct, or raises an error and leaves nothing in it.
        if unsafe { ffi::PyObject_GetBuffer(object.as_ptr(), &mut *buffer, ffi::PyBUF_RECORDS_RO) } != 0 {
            return Err(PyErr::fetch(object.py()));
        }
        let owner = Owner::Buffer(buffer);
        let Owner::Buffer(buffer) = &owner else { unreachable!() };
        let text = if buffer.format.is_null() {
            c"B"
        } else {
            // SAFETY: it is a string of Python's, and stays as long as the buffer.
            unsafe { CStr::from_ptr(buffer.format) }
        };
        let known = type_of(text.to_bytes(), buffer.itemsize as usize);
        let (dtype, is_swapped) = known.ok_or_else(|| {
            let text = format!("numbers of the format {text:?} are not supported");
            PyTypeError::new_err(text)
        })?;
        let ndim = buffer.ndim as usize;
        // SAFETY: with these flags, both have an entry for every axis, or are null if there is none.
        let (shape, strides) = unsafe { (list(buffer.shape, ndim), list(buffer.strides, ndim)) };
        Ok(View {
            start: buffer.buf.cast(),
            dtype,
            shape: shape.iter().map(|&n| n as usize).collect(),
            strides: strides.to_vec(),
            is_read_only: buffer.readonly != 0,
            is_swapped,
            _owner: owner,
        })
    }

    fn of_dlpack(object: &Bound<'_, PyAny>) -> PyResult<View> {
        let py = object.py();
        let Some(ask) = object.getattr_opt(intern!(py, "__dlpack__"))? else {
            let text = format!("{} is no tensor and has no buffer", object.get_type().name()?);
            return Err(PyTypeError::new_err(text));
        };
        let options = PyDict::new(py);
        options.set_item(intern!(py, "max_version"), (1, 0))?;
        let capsule = match ask.call((), Some(&options)) {
            // It is from before DLPack 1.0.
            Err(error) if error.is_instance_of::<PyTypeError>(py) => ask.call0()?,
            answer => answer?,
        };
        let pointer = |name: &CStr, used: &CStr| {
            // SAFETY: Python checks the name before it gives the pointer. With the other name, nobody else takes the
            // tensor over, and `Owner` gives it back.
            unsafe {
                if ffi::PyCapsule_IsValid(capsule.as_ptr(), name.as_ptr()) != 1 {
                    return None;
                }
                let pointer = ffi::PyCapsule_GetPointer(capsule.as_ptr(), name.as_ptr());
                ffi::PyCapsule_SetName(capsule.as_ptr(), used.as_ptr());
                Some(pointer)
            }
        };
        // SAFETY: the name says which struct it is.
        let (owner, tensor, is_read_only) = unsafe {
            if let Some(pointer) = pointer(dlpack::NEW, dlpack::NEW_USED) {
                let managed = pointer.cast::<Versioned>();
                let is_read_only = (*managed).flags & dlpack::READ_ONLY != 0;
                (Owner::New(managed), &(*managed).tensor, is_read_only)
            } else if let Some(pointer) = pointer(dlpack::OLD, dlpack::OLD_USED) {
                let managed = pointer.cast::<Managed>();
                (Owner::Old(managed), &(*managed).tensor, false)
            } else {
                return Err(PyTypeError::new_err("__dlpack__ gave no tensor"));
            }
        };
        if tensor.device[0] != dlpack::CPU {
            return Err(PyBufferError::new_err("these numbers are not in the memory of the CPU"));
        }
        let dtype = tensor
            .dtype
            .dtype()
            .ok_or_else(|| PyTypeError::new_err("this type of numbers is not supported"))?;
        let ndim = tensor.ndim as usize;
        // SAFETY: both have an entry for every axis, and strides may be missing.
        let (shape, strides) = unsafe { (list(tensor.shape, ndim), list(tensor.strides, ndim)) };
        let shape: Vec<_> = shape.iter().map(|&n| n as usize).collect();
        let strides = if tensor.strides.is_null() {
            steps(&shape, dtype.size())
        } else {
            strides
                .iter()
                .map(|&step| step as isize * dtype.size() as isize)
                .collect()
        };
        let start = tensor.data.cast::<u8>().wrapping_add(tensor.byte_offset as usize);
        Ok(View {
            start,
            dtype,
            shape,
            strides,
            is_read_only,
            is_swapped: false,
            _owner: owner,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Bytes from one number to the next along each axis.
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    /// Whether the bytes of each number are in the order that this machine does not have, as in arrays that come from
    /// a FITS file.
    pub fn is_swapped(&self) -> bool {
        self.is_swapped
    }

    pub fn is_read_only(&self) -> bool {
        self.is_read_only
    }

    /// Whether the numbers lie in C order without gaps.
    pub fn is_contiguous(&self) -> bool {
        let steps = steps(&self.shape, self.dtype.size());
        let mut axes = self.shape.iter().zip(&self.strides).zip(&steps);
        self.shape.contains(&0) || axes.all(|((&n, step), expected)| n == 1 || step == expected)
    }

    fn size(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size()
    }

    /// The bytes, if there are no gaps between them.
    pub fn bytes(&self) -> Result<&[u8]> {
        self.check_gaps()?;
        if self.size() == 0 {
            return Ok(&[]);
        }
        // SAFETY: the owner says that these bytes are there.
        Ok(unsafe { std::slice::from_raw_parts(self.start, self.size()) })
    }

    /// The bytes to write to.
    pub fn bytes_mut(&mut self) -> Result<&mut [u8]> {
        self.check_gaps()?;
        if self.is_read_only {
            return Err(Error::Argument("this array is read-only".into()));
        }
        if self.size() == 0 {
            return Ok(&mut []);
        }
        // SAFETY: as above, and the caller of the Python function has given them to us to write to.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.start, self.size()) })
    }

    /// The numbers, if they are of this type, in the order of this machine, and without gaps.
    pub fn numbers<T: Element>(&self) -> Result<&[T]> {
        let bytes = self.bytes()?;
        self.check_type::<T>()?;
        // SAFETY: the type fits and the start is aligned.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / size_of::<T>()) })
    }

    pub fn numbers_mut<T: Element>(&mut self) -> Result<&mut [T]> {
        self.check_type::<T>()?;
        let bytes = self.bytes_mut()?;
        // SAFETY: as above.
        Ok(unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len() / size_of::<T>()) })
    }

    /// Copy the numbers in C order, in the order of bytes that they have.
    pub fn copy_to(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.size());
        if let Ok(bytes) = self.bytes() {
            return out.copy_from_slice(bytes);
        }
        let size = self.dtype.size();
        let mut index = vec![0; self.shape.len()];
        for number in out.chunks_exact_mut(size) {
            let steps = index.iter().zip(&self.strides).map(|(&i, step)| i as isize * step);
            let from = self.start.wrapping_offset(steps.sum());
            // SAFETY: the index is inside of the shape, so the owner says that this number is there.
            unsafe { std::ptr::copy_nonoverlapping(from, number.as_mut_ptr(), size) };
            for (i, n) in index.iter_mut().zip(&self.shape).rev() {
                *i += 1;
                if *i < *n {
                    break;
                }
                *i = 0;
            }
        }
    }

    fn check_gaps(&self) -> Result<()> {
        if self.is_contiguous() {
            return Ok(());
        }
        Err(Error::Argument(
            "there are gaps between these numbers, or they are not in C order".into(),
        ))
    }

    fn check_type<T: Element>(&self) -> Result<()> {
        if self.dtype != T::DTYPE || self.is_swapped {
            let order = if self.is_swapped { " in another byte order" } else { "" };
            let (name, wanted) = (self.dtype.name(), T::DTYPE.name());
            return Err(Error::Argument(format!(
                "these numbers are {name}{order}, and not {wanted}"
            )));
        }
        if self.size() > 0 && !self.start.addr().is_multiple_of(align_of::<T>()) {
            return Err(Error::Argument("these numbers are not aligned".into()));
        }
        Ok(())
    }
}

/// # Safety
/// `start` is null or points to `n` of them.
unsafe fn list<'a, T>(start: *const T, n: usize) -> &'a [T] {
    if n == 0 || start.is_null() {
        return &[];
    }
    // SAFETY: the caller says so.
    unsafe { std::slice::from_raw_parts(start, n) }
}

/// The strides of numbers without gaps.
fn steps(shape: &[usize], size: usize) -> Vec<isize> {
    let mut steps = vec![0; shape.len()];
    let mut step = size as isize;
    for (at, &n) in steps.iter_mut().zip(shape).rev() {
        *at = step;
        step = step.wrapping_mul(n as isize);
    }
    steps
}

/// What the buffer protocol calls a type, and whether its bytes are swapped.
fn type_of(format: &[u8], size: usize) -> Option<(DType, bool)> {
    let (is_swapped, letters) = match format {
        [b'>' | b'!', rest @ ..] => (cfg!(target_endian = "little"), rest),
        [b'<', rest @ ..] => (cfg!(target_endian = "big"), rest),
        [b'@' | b'=', rest @ ..] => (false, rest),
        letters => (false, letters),
    };
    let dtype = match (letters, size) {
        (b"?", 1) => DType::Bool,
        (b"B" | b"c", 1) => DType::UInt8,
        (b"b", 1) => DType::Int8,
        (b"H", 2) => DType::UInt16,
        (b"h", 2) => DType::Int16,
        // A long has 4 or 8 bytes.
        (b"I" | b"L", 4) => DType::UInt32,
        (b"i" | b"l", 4) => DType::Int32,
        (b"Q" | b"L", 8) => DType::UInt64,
        (b"q" | b"l", 8) => DType::Int64,
        (b"e", 2) => DType::Float16,
        (b"f", 4) => DType::Float32,
        (b"d", 8) => DType::Float64,
        (b"Zf", 8) => DType::Complex64,
        (b"Zd", 16) => DType::Complex128,
        _ => return None,
    };
    Some((dtype, is_swapped && size > 1))
}

const _: () = assert!(
    size_of::<*mut c_void>() == 8,
    "DLPack is only tested on systems with 64 bits"
);
