//! Arrays for Python: what leaves goes to PyTorch, JAX or NumPy without a copy, and what comes in from any of them is
//! used where it is. None of these libraries has to be there.

pub mod arrow;
mod between;
mod dlpack;
pub mod gpu;
mod join;
mod stack;
mod view;

use std::convert::Infallible;
use std::ffi::{CStr, c_int, c_long, c_void};
use std::io;
use std::path::Path;

use pyo3::exceptions::{
    PyBufferError, PyFileNotFoundError, PyMemoryError, PyNotImplementedError, PyOSError, PyPermissionError,
    PyRuntimeError, PyTypeError, PyUnicodeError, PyValueError,
};
use pyo3::panic::PanicException;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PySequence, PyString, PyTuple};
use pyo3::{PyTypeInfo, ffi};

use crate::{Array, DType, Error, intern};
use dlpack::Exchange;
pub use gpu::Gpu;
pub use join::join;
pub use stack::{mark, pad, room_for, split, stack, take};
pub use view::View;

impl From<Error> for PyErr {
    fn from(error: Error) -> PyErr {
        match error {
            Error::Argument(text) => PyValueError::new_err(text),
            Error::Encoding(text) => PyUnicodeError::new_err(text),
            Error::File(text) => PyOSError::new_err(text),
            Error::Missing(text) => PyFileNotFoundError::new_err(text),
            Error::Forbidden(text) => PyPermissionError::new_err(text),
            Error::Unsupported(text) => PyNotImplementedError::new_err(text),
            Error::Memory(text) => PyMemoryError::new_err(text),
            Error::Internal(text) => PyRuntimeError::new_err(text),
        }
    }
}

/// What the system says about the file `path`, as Python itself raises it: `FileExistsError`, `IsADirectoryError` or
/// another `OSError`, with its number.
pub fn os_error(path: &Path, error: io::Error) -> PyErr {
    // Python finds its own number for one of Windows, and the class that goes with it.
    #[cfg(windows)]
    if let Some(number) = error.raw_os_error() {
        let text = error.to_string().replace(&format!(" (os error {number})"), "");
        return PyOSError::new_err((0, text, path.to_path_buf(), number));
    }
    let (number, text) = match error.raw_os_error() {
        // The number follows the text, and Python shows it anyway.
        Some(number) => (number, error.to_string().replace(&format!(" (os error {number})"), "")),
        None if error.kind() == io::ErrorKind::InvalidInput => (libc::EINVAL, error.to_string()),
        None if error.kind() == io::ErrorKind::AlreadyExists => (libc::EEXIST, error.to_string()),
        None if error.kind() == io::ErrorKind::IsADirectory => (libc::EISDIR, error.to_string()),
        None => (libc::EIO, error.to_string()),
    };
    PyOSError::new_err((number, text, path.to_path_buf()))
}

/// Adds the classes `Array` and `Batch` to a module, `room` for any tensor, `tensors_to_arrow`, and what the workers of
/// a training loader need to hand over their batches: `shared_room`, `leaving` and `arrive`.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    find_types_of_python(module.py())?;
    between::register(module)?;
    module.add_class::<PyArray>()?;
    module.add_class::<arrow::Batch>()?;
    module.add_function(wrap_pyfunction!(arrow::tensors_to_arrow, module)?)?;
    module.add_function(wrap_pyfunction!(stack::room, module)?)
}

/// PyO3 looks these up at their first use, and holds a lock meanwhile, as [`known`] says. Nobody forks during an
/// import.
fn find_types_of_python(py: Python<'_>) -> PyResult<()> {
    PySequence::type_object(py);
    PanicException::type_object(py);
    PyTuple::empty(py).try_iter()?.size_hint();
    Ok(())
}

/// The library whose tensors somebody wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Library {
    /// None: an `Array`, which any library can take over later.
    Nobody,
    /// Tensors of the module `torch`.
    PyTorch,
    /// Arrays of the module `jax`, on its device for the CPU.
    Jax,
    /// Arrays of the module `numpy`.
    NumPy,
}

impl Library {
    /// From its name, from the module itself, or from None.
    pub fn of(object: &Bound<'_, PyAny>) -> PyResult<Library> {
        if object.is_none() {
            return Ok(Library::Nobody);
        }
        let name = match object.extract::<String>() {
            Ok(name) => name,
            Err(_) => object.getattr(intern!(object.py(), "__name__"))?.extract()?,
        };
        match name.as_str() {
            "torch" | "pytorch" => Ok(Library::PyTorch),
            "jax" | "jax.numpy" => Ok(Library::Jax),
            "numpy" => Ok(Library::NumPy),
            _ => Err(PyValueError::new_err(format!(
                "{name} is not torch, jax, numpy or None"
            ))),
        }
    }
}

impl Library {
    /// The name of its module.
    pub fn name(self) -> Option<&'static str> {
        match self {
            Library::Nobody => None,
            Library::PyTorch => Some("torch"),
            Library::Jax => Some("jax"),
            Library::NumPy => Some("numpy"),
        }
    }
}

impl<'py> FromPyObject<'_, 'py> for Library {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Library> {
        Library::of(&object)
    }
}

/// What `find` has found the first time. Other threads of Python can run meanwhile, and one of them may fork. If this
/// one had a lock then, as with [`PyOnceLock::get_or_init`], the child would wait for it for ever. So nobody has one
/// while they search, and two threads can do so at the same time.
#[inline]
pub fn known<'a, T, E>(
    py: Python<'_>,
    place: &'a PyOnceLock<T>,
    find: impl FnOnce() -> Result<T, E>,
) -> Result<&'a T, E> {
    if place.get(py).is_none() {
        // If another thread was quicker, it has found the same.
        let _ = place.set(py, find()?);
    }
    Ok(place.get(py).expect("somebody has found it"))
}

/// A string of Python that is made once for each place in the code, for example the name of an attribute. It is used
/// like the macro `intern` of PyO3, and unlike that, it does not get in the way of a child process.
#[macro_export]
macro_rules! intern {
    ($py:expr, $text:expr) => {{
        static NAME: $crate::python::Name = $crate::python::Name::new($text);
        NAME.get($py)
    }};
}

/// What the macro [`intern`](crate::intern) needs.
#[doc(hidden)]
pub struct Name(&'static str, PyOnceLock<Py<PyString>>);

impl Name {
    pub const fn new(text: &'static str) -> Name {
        Name(text, PyOnceLock::new())
    }

    #[inline]
    pub fn get<'py>(&self, py: Python<'py>) -> &Bound<'py, PyString> {
        let make = || Ok::<_, Infallible>(PyString::intern(py, self.0).unbind());
        let Ok(name) = known(py, &self.1, make);
        name.bind(py)
    }
}

/// A function of another library, which is looked up once.
fn function<'py>(
    py: Python<'py>,
    place: &'static PyOnceLock<Py<PyAny>>,
    module: &str,
    name: &str,
) -> PyResult<&'py Bound<'py, PyAny>> {
    let find = || PyResult::Ok(py.import(module)?.getattr(name)?.unbind());
    Ok(known(py, place, find)?.bind(py))
}

impl Array {
    /// The numbers as a tensor of a library, without a copy.
    ///
    /// JAX makes 32 bits of 64, unless `jax_enable_x64` is on. That would change numbers without a word, so it is an
    /// error here.
    pub fn into_python(self, py: Python<'_>, library: Library) -> PyResult<Bound<'_, PyAny>> {
        static TORCH: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        static JAX: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        static NUMPY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        if library == Library::PyTorch {
            static EXCHANGE: PyOnceLock<Option<&'static Exchange>> = PyOnceLock::new();
            let find = || Exchange::of(py.import("torch")?.getattr("Tensor")?.cast()?);
            let exchange = known(py, &EXCHANGE, find)?;
            if let Some(made) = exchange.and_then(|exchange| exchange.give(py, &self)) {
                return made;
            }
            // A capsule needs no Python object of ours in between.
            let is_new = self.is_read_only();
            return function(py, &TORCH, "torch.utils.dlpack", "from_dlpack")?
                .call1((dlpack::capsule(py, &self, is_new, 0)?,));
        }
        let (dtype, array) = (self.dtype(), Bound::new(py, PyArray::from(self))?);
        match library {
            Library::Nobody | Library::PyTorch => Ok(array.into_any()),
            Library::NumPy if dtype == DType::BFloat16 => Err(PyTypeError::new_err("NumPy has no bfloat16")),
            Library::NumPy => {
                let axes = array.get().shape.len();
                let made = function(py, &NUMPY, "numpy", "asarray")?.call1((array,))?;
                // The most are 32 or 64, which depends on the version. An array with more comes back inside of another.
                if axes > 32 && made.getattr(intern!(py, "ndim"))?.extract::<usize>()? != axes {
                    return Err(PyTypeError::new_err(format!(
                        "this NumPy has no arrays with {axes} axes"
                    )));
                }
                Ok(made)
            }
            Library::Jax => {
                let made = function(py, &JAX, "jax.dlpack", "from_dlpack")?.call1((array,))?;
                let size: usize = made
                    .getattr(intern!(py, "dtype"))?
                    .getattr(intern!(py, "itemsize"))?
                    .extract()?;
                if size == dtype.size() {
                    return Ok(made);
                }
                Err(PyTypeError::new_err(format!(
                    "jax made {} of {}, which changes numbers. Let JAX have 64 bits, with \
                     jax.config.update(\"jax_enable_x64\", True), or ask for 32 if you can",
                    made.getattr(intern!(py, "dtype"))?.getattr(intern!(py, "name"))?,
                    dtype.name()
                )))
            }
        }
    }
}

/// Numbers in memory that any library can take over without a copy, with DLPack or with the buffer protocol.
#[pyclass(frozen, name = "Array", module = "bolide")]
pub struct PyArray {
    array: Array,
    // What the buffer protocol points to.
    shape: Box<[ffi::Py_ssize_t]>,
    strides: Box<[ffi::Py_ssize_t]>,
}

impl From<Array> for PyArray {
    fn from(array: Array) -> PyArray {
        let shape: Box<[_]> = array.shape().iter().map(|&n| n as ffi::Py_ssize_t).collect();
        let mut strides = shape.clone();
        let mut step = array.dtype().size() as ffi::Py_ssize_t;
        for stride in strides.iter_mut().rev() {
            step *= std::mem::replace(stride, step);
        }
        PyArray { array, shape, strides }
    }
}

/// What the buffer protocol calls a type, if it has a name for it.
fn format(dtype: DType) -> Option<&'static CStr> {
    let format = match dtype {
        DType::Bool => c"?",
        DType::UInt8 => c"B",
        DType::Int8 => c"b",
        DType::UInt16 => c"H",
        DType::Int16 => c"h",
        DType::UInt32 => c"I",
        DType::Int32 => c"i",
        // NumPy has a type for each name of C, and its own int64 is the `long` of a system where that has 64 bits.
        DType::UInt64 if size_of::<c_long>() == 8 => c"L",
        DType::UInt64 => c"Q",
        DType::Int64 if size_of::<c_long>() == 8 => c"l",
        DType::Int64 => c"q",
        DType::Float16 => c"e",
        DType::BFloat16 => return None,
        DType::Float32 => c"f",
        DType::Float64 => c"d",
        DType::Complex64 => c"Zf",
        DType::Complex128 => c"Zd",
    };
    Some(format)
}

#[pymethods]
impl PyArray {
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = stream;
        if dl_device.is_some_and(|device| device.0 != dlpack::CPU) {
            return Err(PyBufferError::new_err("these numbers are in the memory of the CPU"));
        }
        let is_new = max_version.is_some_and(|version| version.0 >= 1);
        if copy == Some(true) {
            let copy = py.detach(|| self.array.copied())?;
            return dlpack::capsule(py, &copy, is_new, dlpack::IS_COPIED);
        }
        if self.array.is_read_only() && !is_new {
            return Err(PyBufferError::new_err(
                "this array is read-only, which needs DLPack 1.0",
            ));
        }
        dlpack::capsule(py, &self.array, is_new, 0)
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (dlpack::CPU, 0)
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.array.dtype().name()
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.array.shape())
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.array.bytes().len()
    }

    /// Where the numbers begin.
    #[getter]
    fn address(&self) -> usize {
        self.array.memory.start().addr()
    }

    fn __repr__(&self) -> String {
        format!(
            "Array(shape={:?}, dtype={})",
            self.array.shape(),
            self.array.dtype().name()
        )
    }

    /// # Safety
    /// Python calls this with a struct that it wants filled.
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        let this = slf.get();
        if flags & ffi::PyBUF_WRITABLE != 0 && this.array.is_read_only() {
            return Err(PyBufferError::new_err("this array is read-only"));
        }
        let has = |flag: c_int| flags & flag == flag;
        let is_long = |&&side: &&ffi::Py_ssize_t| side > 1;
        // Rows and columns only have the same order if there are no numbers, or if they all lie along one axis.
        let is_in_both_orders = this.shape.contains(&0) || this.shape.iter().filter(is_long).count() < 2;
        if has(ffi::PyBUF_F_CONTIGUOUS) && !is_in_both_orders {
            return Err(PyBufferError::new_err(
                "the numbers of this array are in C order, not in that of Fortran",
            ));
        }
        // An array without axes has no list of them, as the protocol says.
        let list = |numbers: &[ffi::Py_ssize_t], flag: c_int| {
            if has(flag) && !numbers.is_empty() {
                numbers.as_ptr().cast_mut()
            } else {
                std::ptr::null_mut()
            }
        };
        let format = format(this.array.dtype());
        let format = format.ok_or_else(|| PyBufferError::new_err("NumPy and the buffer protocol have no bfloat16"))?;
        // SAFETY: the struct is ours to fill. What it points to belongs to the array, to which the struct holds on.
        unsafe {
            (*view).buf = this.array.memory.start().cast::<c_void>();
            (*view).len = this.array.bytes().len() as ffi::Py_ssize_t;
            (*view).readonly = this.array.is_read_only().into();
            (*view).itemsize = this.array.dtype().size() as ffi::Py_ssize_t;
            (*view).format = if has(ffi::PyBUF_FORMAT) {
                format.as_ptr().cast_mut()
            } else {
                std::ptr::null_mut()
            };
            (*view).ndim = this.shape.len() as c_int;
            (*view).shape = list(&this.shape, ffi::PyBUF_ND);
            (*view).strides = list(&this.strides, ffi::PyBUF_STRIDES);
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
            (*view).obj = slf.into_any().into_ptr();
        }
        Ok(())
    }
}
