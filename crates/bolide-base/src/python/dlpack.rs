//! The structs of DLPack, <https://dmlc.github.io/dlpack/latest/>, and the capsules that carry them.

use std::ffi::{CStr, c_int, c_void};
use std::sync::Arc;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyType;

use crate::array::Memory;
use crate::{Array, DType, intern};

pub const CPU: i32 = 1;
/// Flags of a tensor: nobody may write to it, or nobody else has its memory, because it was copied.
pub const READ_ONLY: u64 = 1;
pub const IS_COPIED: u64 = 2;
/// The structs before and since version 1.0, before and after somebody has taken them over.
pub const OLD: &CStr = c"dltensor";
pub const NEW: &CStr = c"dltensor_versioned";
pub const OLD_USED: &CStr = c"used_dltensor";
pub const NEW_USED: &CStr = c"used_dltensor_versioned";

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Type {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
pub struct Tensor {
    pub data: *mut c_void,
    pub device: [i32; 2],
    pub ndim: i32,
    pub dtype: Type,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct Managed {
    pub tensor: Tensor,
    context: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut Managed)>,
}

#[repr(C)]
pub struct Versioned {
    pub version: [u32; 2],
    context: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut Versioned)>,
    pub flags: u64,
    pub tensor: Tensor,
}

/// The functions that a library has in C for its tensors, since version 1.3 of DLPack. They do in a small part of the time
/// what `__dlpack__` does in Python.
#[repr(C)]
pub struct Exchange {
    version: [u32; 2],
    older: *const Exchange,
    make: *const c_void,
    /// Gives a tensor of its own for the same memory. If it fails, it raises an error of Python and does not return 0.
    pub share: unsafe extern "C" fn(*mut ffi::PyObject, *mut *mut Versioned) -> c_int,
    /// Makes a tensor of the library from a struct, which is its own from then on. Errors are as above.
    take: Option<unsafe extern "C" fn(*mut Versioned, *mut *mut ffi::PyObject) -> c_int>,
    /// The same without an owner, so only for as long as nobody else gets to do anything.
    pub look: Option<unsafe extern "C" fn(*mut ffi::PyObject, *mut Tensor) -> c_int>,
    stream: *const c_void,
}

// SAFETY: nobody writes to a table of functions, and Python says when one of them may be called.
unsafe impl Sync for Exchange {}

impl Exchange {
    /// Those for objects of a type. A subclass has none, although Python finds the same ones there, because it can have
    /// its numbers elsewhere. Its `__dlpack__` knows that.
    pub fn of(class: &Bound<'_, PyType>) -> PyResult<Option<&'static Exchange>> {
        let py = class.py();
        let name = intern!(py, "__dlpack_c_exchange_api__");
        let Some(capsule) = class.getattr_opt(name)? else {
            return Ok(None);
        };
        if !class.getattr(intern!(py, "__dict__"))?.contains(name)? {
            return Ok(None);
        }
        let known = c"dlpack_exchange_api";
        // SAFETY: Python checks the name before it gives the pointer. The structs live as long as the process, and what
        // comes before `older` is the same in all versions.
        unsafe {
            if ffi::PyCapsule_IsValid(capsule.as_ptr(), known.as_ptr()) != 1 {
                return Ok(None);
            }
            let mut found = ffi::PyCapsule_GetPointer(capsule.as_ptr(), known.as_ptr()).cast::<Exchange>();
            while !found.is_null() && (*found).version[0] > 1 {
                found = (*found).older.cast_mut();
            }
            Ok(found.as_ref().filter(|found| found.version[0] == 1))
        }
    }
}

impl Tensor {
    pub fn nothing() -> Tensor {
        Tensor {
            data: std::ptr::null_mut(),
            device: [0; 2],
            ndim: 0,
            dtype: Type {
                code: 0,
                bits: 0,
                lanes: 0,
            },
            shape: std::ptr::null_mut(),
            strides: std::ptr::null_mut(),
            byte_offset: 0,
        }
    }

    /// Where the first number is.
    pub fn start(&self) -> *mut u8 {
        self.data.cast::<u8>().wrapping_add(self.byte_offset as usize)
    }
}

impl Type {
    fn of(dtype: DType) -> Type {
        let code = match dtype {
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => 0,
            DType::UInt8 | DType::UInt16 | DType::UInt32 | DType::UInt64 => 1,
            DType::Float16 | DType::Float32 | DType::Float64 => 2,
            DType::BFloat16 => 4,
            DType::Complex64 | DType::Complex128 => 5,
            DType::Bool => 6,
        };
        let bits = 8 * dtype.size() as u8;
        Type { code, bits, lanes: 1 }
    }

    pub fn dtype(self) -> Option<DType> {
        DType::ALL.into_iter().find(|&dtype| Type::of(dtype) == self)
    }
}

/// What a library holds on to: the memory, and the shape that its struct points to.
struct Lease<T> {
    managed: T,
    _memory: Arc<Memory>,
    shape: Vec<i64>,
}

unsafe extern "C" fn end_old(managed: *mut Managed) {
    // SAFETY: `context` is the box that `capsule` leaked, and a library calls this once.
    drop(unsafe { Box::from_raw((*managed).context.cast::<Lease<Managed>>()) });
}

unsafe extern "C" fn end_new(managed: *mut Versioned) {
    // SAFETY: as above.
    drop(unsafe { Box::from_raw((*managed).context.cast::<Lease<Versioned>>()) });
}

/// Python calls this when a capsule dies. If nobody took the tensor over, the capsule still has its first name.
unsafe extern "C" fn forget(capsule: *mut ffi::PyObject) {
    // SAFETY: only capsules that `capsule` made come here, and their pointers are valid until a library renames them.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, OLD.as_ptr()) == 1 {
            end_old(ffi::PyCapsule_GetPointer(capsule, OLD.as_ptr()).cast());
        } else if ffi::PyCapsule_IsValid(capsule, NEW.as_ptr()) == 1 {
            end_new(ffi::PyCapsule_GetPointer(capsule, NEW.as_ptr()).cast());
        }
    }
}

impl Tensor {
    /// What a library needs to know about an array, but for the shape, which has to stay where it is.
    fn of(array: &Array) -> Tensor {
        Tensor {
            data: array.memory.start().cast(),
            device: [CPU, 0],
            ndim: array.shape().len() as i32,
            dtype: Type::of(array.dtype()),
            shape: std::ptr::null_mut(),
            // None are needed when there are no gaps. PyTorch and JAX take that, as version 1.1 of DLPack and all
            // before it say.
            strides: std::ptr::null_mut(),
            byte_offset: 0,
        }
    }
}

fn shape(array: &Array) -> Vec<i64> {
    array.shape().iter().map(|&n| n as i64).collect()
}

/// The struct since version 1.0, for whoever calls its deleter. `flags` are those that the array does not know itself.
fn lend(array: &Array, flags: u64) -> *mut Versioned {
    let lease = Box::leak(Box::new(Lease {
        managed: Versioned {
            version: [1, 0],
            context: std::ptr::null_mut(),
            deleter: Some(end_new),
            flags: flags | if array.is_read_only() { READ_ONLY } else { 0 },
            tensor: Tensor::of(array),
        },
        _memory: array.memory.clone(),
        shape: shape(array),
    }));
    lease.managed.tensor.shape = lease.shape.as_mut_ptr();
    lease.managed.context = (&raw mut *lease).cast();
    &raw mut lease.managed
}

/// The struct before version 1.0.
fn lend_old(array: &Array) -> *mut Managed {
    let lease = Box::leak(Box::new(Lease {
        managed: Managed {
            tensor: Tensor::of(array),
            context: std::ptr::null_mut(),
            deleter: Some(end_old),
        },
        _memory: array.memory.clone(),
        shape: shape(array),
    }));
    lease.managed.tensor.shape = lease.shape.as_mut_ptr();
    lease.managed.context = (&raw mut *lease).cast();
    &raw mut lease.managed
}

/// The struct before version 1.0 has no place for `flags`.
pub fn capsule<'py>(py: Python<'py>, array: &Array, is_new: bool, flags: u64) -> PyResult<Bound<'py, PyAny>> {
    let (pointer, name): (*mut c_void, _) = if is_new {
        (lend(array, flags).cast(), NEW)
    } else {
        (lend_old(array).cast(), OLD)
    };
    // SAFETY: the pointer is not null, and `forget` knows both names.
    unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyCapsule_New(pointer, name.as_ptr(), Some(forget))) }
}

impl Exchange {
    /// The array as a tensor of the library, if it can do that in C.
    pub fn give<'py>(&self, py: Python<'py>, array: &Array) -> Option<PyResult<Bound<'py, PyAny>>> {
        let take = self.take?;
        let mut made = std::ptr::null_mut();
        // SAFETY: the struct is the library's from here on, also if it fails, and what it makes is ours.
        unsafe {
            let made = match take(lend(array, 0), &raw mut made) {
                0 => made,
                _ => std::ptr::null_mut(),
            };
            Some(Bound::from_owned_ptr_or_err(py, made))
        }
    }
}
