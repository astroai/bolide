//! Tensors of the caller, to read from and to write into.

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use pyo3::exceptions::{PyBufferError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::dlpack::{self, Exchange, Managed, Tensor, Versioned};
use crate::{Array, DType, Element, Error, Numbers, Result, intern};

/// The memory of a tensor of PyTorch, JAX or NumPy, or of any other object that has the buffer protocol or DLPack. It
/// stays there as long as this exists.
///
/// Python code can change these numbers while Rust reads them, because another thread may run when this one lets it.
/// Then some of the numbers are the old ones and some the new ones, as in every library that works this way.
pub struct View {
    start: *mut u8,
    dtype: DType,
    shape: Vec<usize>,
    /// Bytes from one number to the next along each axis.
    strides: Vec<isize>,
    is_read_only: bool,
    is_swapped: bool,
    /// The argument that it was, for errors.
    name: Option<&'static str>,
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
        // Another library can have the memory until Python has ended, which frees it then.
        // SAFETY: each of these was handed to us, and is given back once.
        Python::try_attach(|_| unsafe {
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

/// PyTorch can keep the sign of all numbers of a tensor, or that of all imaginary parts, in a flag that nobody sees who
/// looks at the memory. This is such a tensor without the flag, or None if it has none.
fn resolved<'py>(object: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = object.py();
    let mut resolved: Option<Bound<'py, PyAny>> = None;
    for (has_flag, resolve) in [
        (intern!(py, "is_neg"), intern!(py, "resolve_neg")),
        (intern!(py, "is_conj"), intern!(py, "resolve_conj")),
    ] {
        let tensor = resolved.as_ref().unwrap_or(object);
        let Some(has_flag) = tensor.getattr_opt(has_flag)? else {
            break;
        };
        if has_flag.call0()?.is_truthy()? {
            resolved = Some(tensor.call_method0(resolve)?);
        }
    }
    Ok(resolved)
}

/// A tensor of PyTorch or JAX with the same numbers in the memory of the CPU, or None if it is from somebody else.
fn copied<'py>(object: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = object.py();
    if let Some(detach) = object.getattr_opt(intern!(py, "detach"))? {
        return detach.call0()?.call_method0(intern!(py, "cpu")).map(Some);
    }
    let module = object.get_type().module()?;
    if module.to_str()?.starts_with("jax") {
        let there = PyDict::new(py);
        there.set_item(intern!(py, "backend"), "cpu")?;
        let jax = py.import(intern!(py, "jax"))?;
        let devices = jax.call_method(intern!(py, "local_devices"), (), Some(&there))?;
        // This also brings the parts together if they are on several devices.
        return jax
            .call_method1(intern!(py, "device_put"), (object, devices.get_item(0)?))
            .map(Some);
    }
    Ok(None)
}

impl View {
    /// The memory of an object. It is a `TypeError` if it has none that we know how to read, and a `BufferError` if it
    /// is on another device. If the numbers of a tensor are not as they are in memory, this is a copy to read from.
    pub fn of(object: &Bound<'_, PyAny>) -> PyResult<View> {
        // SAFETY: this only asks for the type of an object.
        if unsafe { ffi::PyObject_CheckBuffer(object.as_ptr()) } == 1 {
            match View::of_buffer(object) {
                // That protocol has no bfloat16, but JAX has.
                Err(error) if error.is_instance_of::<PyBufferError>(object.py()) => {}
                answer => return answer,
            }
        }
        let resolved = resolved(object)?;
        let tensor = resolved.as_ref().unwrap_or(object);
        let mut view = match View::of_exchange(tensor)? {
            Some(view) => view,
            None => View::of_dlpack(tensor, false)?,
        };
        // Nobody would ever see what is written into a copy.
        view.is_read_only |= resolved.is_some();
        Ok(view)
    }

    /// The same for a tensor on any device, and for one that PyTorch keeps because it learns: then this is a copy to
    /// read from.
    pub fn fetch(object: &Bound<'_, PyAny>) -> PyResult<View> {
        match View::of(object) {
            Err(error) if !error.is_instance_of::<PyTypeError>(object.py()) => {}
            answer => return answer,
        }
        let mut view = match copied(object)? {
            Some(copy) => View::of(&copy)?,
            None => View::of_dlpack(object, true)?,
        };
        view.is_read_only = true;
        Ok(view)
    }

    /// The same for an object that somebody has given as the argument `name` of a function. Then all errors about it
    /// say which one they mean.
    pub fn of_argument(object: &Bound<'_, PyAny>, name: &'static str) -> PyResult<View> {
        let named = |error: PyErr| {
            let py = object.py();
            let text = format!("{name}: {}", error.value(py));
            if error.is_instance_of::<PyBufferError>(py) {
                PyBufferError::new_err(text)
            } else if error.is_instance_of::<PyTypeError>(py) {
                PyTypeError::new_err(text)
            } else {
                error
            }
        };
        let view = View::of(object).map_err(named)?;
        Ok(View {
            name: Some(name),
            ..view
        })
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
            name: None,
            _owner: owner,
        })
    }

    /// None if the library of the object has no functions for this in C, or if they do not want to give it away.
    /// `__dlpack__` says why.
    fn of_exchange(object: &Bound<'_, PyAny>) -> PyResult<Option<View>> {
        let py = object.py();
        let Some(exchange) = Exchange::of(&object.get_type())? else {
            return Ok(None);
        };
        let has_history = object.getattr_opt(intern!(py, "requires_grad"))?;
        if has_history.is_some_and(|answer| answer.is_truthy().unwrap_or(true)) {
            return Ok(None);
        }
        let mut managed = std::ptr::null_mut();
        // SAFETY: these are the functions for exactly this type.
        if unsafe { (exchange.share)(object.as_ptr(), &mut managed) } != 0 {
            drop(PyErr::take(py));
            return Ok(None);
        }
        let owner = Owner::New(managed);
        // SAFETY: it is a tensor, because there was no error. What comes before the flags is the same in all versions.
        let (version, flags) = unsafe { ((*managed).version, (*managed).flags) };
        if version[0] != 1 {
            return Ok(None);
        }
        // SAFETY: the version says which struct it is, and the owner keeps it.
        let tensor = unsafe { &(*managed).tensor };
        View::of_tensor(owner, tensor, flags & dlpack::READ_ONLY != 0).map(Some)
    }

    /// Since DLPack 1.0, one can ask for a copy on the CPU.
    fn of_dlpack(object: &Bound<'_, PyAny>, is_copy: bool) -> PyResult<View> {
        let py = object.py();
        let Some(ask) = object.getattr_opt(intern!(py, "__dlpack__"))? else {
            let text = format!("{} is no tensor and has no buffer", object.get_type().name()?);
            return Err(PyTypeError::new_err(text));
        };
        let options = PyDict::new(py);
        options.set_item(intern!(py, "max_version"), (1, 0))?;
        if is_copy {
            options.set_item(intern!(py, "dl_device"), (dlpack::CPU, 0))?;
        }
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
        // SAFETY: the name says which struct it is. What comes before the flags is the same in all versions, and the
        // rest only in those whose first number is 1.
        let (owner, tensor, is_read_only) = unsafe {
            if let Some(pointer) = pointer(dlpack::NEW, dlpack::NEW_USED) {
                let managed = pointer.cast::<Versioned>();
                let owner = Owner::New(managed);
                let version = (*managed).version[0];
                if version != 1 {
                    let text = format!("this is a tensor of version {version} of DLPack, and only version 1 is known");
                    return Err(PyBufferError::new_err(text));
                }
                let is_read_only = (*managed).flags & dlpack::READ_ONLY != 0;
                (owner, &(*managed).tensor, is_read_only)
            } else if let Some(pointer) = pointer(dlpack::OLD, dlpack::OLD_USED) {
                let managed = pointer.cast::<Managed>();
                (Owner::Old(managed), &(*managed).tensor, false)
            } else {
                return Err(PyTypeError::new_err("__dlpack__ gave no tensor"));
            }
        };
        View::of_tensor(owner, tensor, is_read_only)
    }

    /// `owner` keeps what `tensor` points to.
    fn of_tensor(owner: Owner, tensor: &Tensor, is_read_only: bool) -> PyResult<View> {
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
        // PyTorch has tensors that only know their shape.
        if tensor.data.is_null() && !shape.contains(&0) {
            return Err(PyBufferError::new_err(
                "the numbers of this tensor are nowhere in memory",
            ));
        }
        let strides = if tensor.strides.is_null() {
            steps(&shape, dtype.size())
        } else {
            strides
                .iter()
                .map(|&step| step as isize * dtype.size() as isize)
                .collect()
        };
        Ok(View {
            start: tensor.start(),
            dtype,
            shape,
            strides,
            is_read_only,
            is_swapped: false,
            name: None,
            _owner: owner,
        })
    }

    /// The type of the numbers.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The sides of the tensor.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Bytes from one number to the next along each axis.
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    /// Whether the bytes of each number are in the order that this machine does not have, as in arrays that
    /// NumPy has mapped from a file with the highest byte first.
    pub fn is_swapped(&self) -> bool {
        self.is_swapped
    }

    /// Whether nobody may write to it, or whether it is a copy that nobody would see.
    pub fn is_read_only(&self) -> bool {
        self.is_read_only
    }

    /// Whether the numbers lie in C order without gaps.
    pub fn is_contiguous(&self) -> bool {
        has_no_gaps(&self.shape, &self.strides, self.dtype.size())
    }

    fn size(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size()
    }

    /// The bytes, if there are no gaps between them. Whoever takes them has to ask [`View::is_swapped`], or takes those
    /// of [`View::native_bytes`].
    pub fn bytes(&self) -> Result<&[u8]> {
        self.check_gaps()?;
        if self.size() == 0 {
            return Ok(&[]);
        }
        // SAFETY: the owner says that these bytes are there.
        Ok(unsafe { std::slice::from_raw_parts(self.start, self.size()) })
    }

    /// The same, which is an error if each number has its bytes in the order that this machine does not have.
    pub fn native_bytes(&self) -> Result<&[u8]> {
        self.check_order()?;
        self.bytes()
    }

    /// The bytes to write to, for numbers as this machine has them.
    pub fn bytes_mut(&mut self) -> Result<&mut [u8]> {
        self.check_order()?;
        self.check_gaps()?;
        if self.is_read_only {
            return Err(self.wrong("this array is read-only"));
        }
        if self.size() == 0 {
            return Ok(&mut []);
        }
        // SAFETY: as above, and the caller of the Python function has given them to us to write to.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.start, self.size()) })
    }

    /// The same numbers for whoever takes an [`Array`], not copied. That is an error if there are gaps between them, or
    /// if they have the bytes in the wrong order.
    pub fn into_array(self) -> Result<Array> {
        let (dtype, shape) = (self.dtype, self.shape.clone());
        if self.native_bytes()?.is_empty() {
            return Array::new(dtype, &shape);
        }
        Array::shared(Arc::new(Dense(self)), 0, dtype, &shape)
    }

    /// The numbers, if they are of this type, in the order of this machine, and without gaps.
    pub fn numbers<T: Element>(&self) -> Result<&[T]> {
        let bytes = self.bytes()?;
        self.check_type::<T>()?;
        // SAFETY: any bytes are a valid value of such a type.
        let (_, numbers, _) = unsafe { bytes.align_to() };
        Ok(numbers)
    }

    /// The same to write to. It is also an error if the tensor is read-only.
    pub fn numbers_mut<T: Element>(&mut self) -> Result<&mut [T]> {
        self.check_type::<T>()?;
        // SAFETY: as above, and any such value is some bytes.
        let (_, numbers, _) = unsafe { self.bytes_mut()?.align_to_mut() };
        Ok(numbers)
    }

    /// Copy the numbers in C order, in the order of bytes that they have.
    pub fn copy_to(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.size());
        match self.bytes() {
            Ok(bytes) => out.copy_from_slice(bytes),
            Err(_) => self.collect(0, out),
        }
    }

    /// Copy some of the numbers to where they lie side by side.
    fn collect(&self, first: usize, out: &mut [u8]) {
        // SAFETY: the owner says that these numbers are there.
        unsafe { collect(self.start, &self.shape, &self.strides, self.dtype.size(), first, out) }
    }

    fn wrong(&self, what: &str) -> Error {
        Error::Argument(match self.name {
            Some(name) => format!("{name}: {what}"),
            None => what.to_owned(),
        })
    }

    fn check_gaps(&self) -> Result<()> {
        let text = "there are gaps between these numbers, or they are not in C order";
        self.is_contiguous().then_some(()).ok_or_else(|| self.wrong(text))
    }

    fn check_order(&self) -> Result<()> {
        let text = "the bytes of these numbers are in the other order";
        (!self.is_swapped).then_some(()).ok_or_else(|| self.wrong(text))
    }

    /// If this is no error, all bytes are whole numbers of this type, which begin where the processor wants them to.
    fn check_type<T: Element>(&self) -> Result<()> {
        if self.dtype != T::DTYPE || self.is_swapped {
            let order = if self.is_swapped { " in another byte order" } else { "" };
            let (name, wanted) = (self.dtype.name(), T::DTYPE.name());
            return Err(self.wrong(&format!("these numbers are {name}{order}, and not {wanted}")));
        }
        if self.size() > 0 && !self.start.addr().is_multiple_of(align_of::<T>()) {
            return Err(self.wrong("these numbers are not aligned"));
        }
        Ok(())
    }
}

/// A view without gaps between its numbers.
struct Dense(View);

impl AsRef<[u8]> for Dense {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes().unwrap_or_default()
    }
}

impl Numbers for View {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn is_swapped(&self) -> bool {
        self.is_swapped
    }

    fn part<'a>(&'a self, first: usize, count: usize, room: &'a mut Vec<u8>) -> &'a [u8] {
        let size = self.dtype.size();
        let all = self.shape.iter().product();
        assert!(first <= all && count <= all - first, "there are only {all} numbers");
        if let Ok(bytes) = self.bytes() {
            return &bytes[first * size..][..count * size];
        }
        room.resize(count * size, 0);
        self.collect(first, room);
        room
    }
}

/// Whether numbers lie in C order without gaps. The strides count bytes or numbers, and a number has this size in that.
pub(super) fn has_no_gaps<T: Copy + TryInto<isize>>(shape: &[usize], strides: &[T], size: usize) -> bool {
    // This is asked for each tensor of a batch, so it makes no list of the strides that there should be.
    let mut step = size as isize;
    let mut axes = shape.iter().zip(strides).rev();
    shape.contains(&0)
        || axes.all(|(&side, &stride)| {
            let is_next = side == 1 || stride.try_into().is_ok_and(|stride| stride == step);
            step = step.wrapping_mul(side as isize);
            is_next
        })
}

/// Copy numbers of this size, from number `first` in C order on, to where they lie side by side.
///
/// # Safety
/// The numbers are where the shape and the strides say, and `out` begins and ends with a whole one.
pub(super) unsafe fn collect(
    start: *const u8,
    shape: &[usize],
    strides: &[isize],
    size: usize,
    first: usize,
    out: &mut [u8],
) {
    // So many numbers have no gaps between them, whatever the axes before `outer` do.
    let (mut run, mut outer) = (1, shape.len());
    while outer > 0 && (shape[outer - 1] == 1 || strides[outer - 1] == (run * size) as isize) {
        run *= shape[outer - 1];
        outer -= 1;
    }
    let (shape, strides) = (&shape[..outer], &strides[..outer]);
    let mut index = vec![0; outer];
    let (mut block, mut skip) = (first / run, first % run);
    for (i, &n) in index.iter_mut().zip(shape).rev() {
        (*i, block) = (block % n, block / n);
    }
    let steps = index.iter().zip(strides).map(|(&i, step)| i as isize * step);
    let mut from = start.wrapping_offset(steps.sum());
    let mut rest = out;
    while !rest.is_empty() {
        let (part, more) = rest.split_at_mut(((run - skip) * size).min(rest.len()));
        // SAFETY: the index is inside of the shape, and the caller says that these numbers are there.
        unsafe { copy(from.wrapping_add(skip * size), part) };
        (rest, skip) = (more, 0);
        for ((i, &n), &step) in index.iter_mut().zip(shape).zip(strides).rev() {
            (*i, from) = (*i + 1, from.wrapping_offset(step));
            if *i < n {
                break;
            }
            (*i, from) = (0, from.wrapping_offset(step.wrapping_mul(-(n as isize))));
        }
    }
}

/// Copy a few bytes without a call for the usual sizes of one number.
///
/// # Safety
/// `from` points to as many bytes as `to` has.
#[inline(always)]
pub(super) unsafe fn copy(from: *const u8, to: &mut [u8]) {
    // SAFETY: the caller says so.
    unsafe {
        match to.len() {
            1 => to[0] = *from,
            2 => std::ptr::copy_nonoverlapping(from, to.as_mut_ptr(), 2),
            4 => std::ptr::copy_nonoverlapping(from, to.as_mut_ptr(), 4),
            8 => std::ptr::copy_nonoverlapping(from, to.as_mut_ptr(), 8),
            size => std::ptr::copy_nonoverlapping(from, to.as_mut_ptr(), size),
        }
    }
}

/// # Safety
/// `start` is null or points to `n` of them.
pub(super) unsafe fn list<'a, T>(start: *const T, n: usize) -> &'a [T] {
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
        // A long double is only longer than this on other systems than Windows.
        (b"d" | b"g", 8) => DType::Float64,
        (b"Zf", 8) => DType::Complex64,
        (b"Zd" | b"Zg", 16) => DType::Complex128,
        _ => return None,
    };
    Some((dtype, is_swapped && size > 1))
}

const _: () = assert!(
    size_of::<*mut c_void>() == 8,
    "DLPack is only tested on systems with 64 bits"
);
