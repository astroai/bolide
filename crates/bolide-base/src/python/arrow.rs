//! The C data interface of Arrow: <https://arrow.apache.org/docs/format/CDataInterface.html>

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Mutex, PoisonError};
use std::{ptr, slice};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyTuple};

use super::View;
use crate::arrow::{self, Column, Lent, Starts, Texts, Values};
use crate::{Array, DType, intern};

const NULLABLE: i64 = 2;
/// The names of capsules.
const SCHEMA: &CStr = c"arrow_schema";
const DATA: &CStr = c"arrow_array";

#[repr(C)]
struct Schema {
    format: *const c_char,
    name: *const c_char,
    metadata: *const c_char,
    flags: i64,
    n_children: i64,
    children: *mut *mut Schema,
    dictionary: *mut Schema,
    release: Option<unsafe extern "C" fn(*mut Schema)>,
    private_data: *mut c_void,
}

#[repr(C)]
struct Data {
    length: i64,
    null_count: i64,
    offset: i64,
    n_buffers: i64,
    n_children: i64,
    buffers: *mut *const c_void,
    children: *mut *mut Data,
    dictionary: *mut Data,
    release: Option<unsafe extern "C" fn(*mut Data)>,
    private_data: *mut c_void,
}

/// What a [`Schema`] points to.
struct SchemaParts {
    _format: CString,
    _name: CString,
    _metadata: Vec<u8>,
    children: Vec<*mut Schema>,
}

/// What a [`Data`] points to.
struct DataParts {
    _arrays: Vec<Option<Array>>,
    buffers: Vec<*const c_void>,
    children: Vec<*mut Data>,
}

/// Text for C, which cannot hold a zero.
fn text(text: &str) -> CString {
    CString::new(text.replace('\0', "")).unwrap_or_default()
}

/// The number of pairs, and then the length and the bytes of each key and value.
fn metadata(notes: &[(String, String)]) -> Vec<u8> {
    let mut bytes = Vec::new();
    if notes.is_empty() {
        return bytes;
    }
    bytes.extend((notes.len() as i32).to_ne_bytes());
    for text in notes.iter().flat_map(|(key, value)| [key, value]) {
        bytes.extend((text.len() as i32).to_ne_bytes());
        bytes.extend(text.as_bytes());
    }
    bytes
}

fn schema(column: &Column) -> Schema {
    let children = column
        .children
        .iter()
        .map(|child| Box::into_raw(Box::new(schema(child))));
    let (format, name) = (text(&column.format), text(&column.name));
    let metadata = metadata(&column.notes);
    let mut parts = Box::new(SchemaParts {
        children: children.collect(),
        _format: format,
        _name: name,
        _metadata: metadata,
    });
    Schema {
        format: parts._format.as_ptr(),
        name: parts._name.as_ptr(),
        metadata: if parts._metadata.is_empty() {
            ptr::null()
        } else {
            parts._metadata.as_ptr().cast()
        },
        flags: NULLABLE,
        n_children: parts.children.len() as i64,
        children: parts.children.as_mut_ptr(),
        dictionary: ptr::null_mut(),
        release: Some(release_schema),
        private_data: Box::into_raw(parts).cast(),
    }
}

fn data(column: Column) -> Data {
    let children = column
        .children
        .into_iter()
        .map(|child| Box::into_raw(Box::new(data(child))));
    let start = |array: &Option<Array>| {
        array
            .as_ref()
            .map_or(ptr::null(), |array| array.bytes().as_ptr().cast())
    };
    let mut parts = Box::new(DataParts {
        buffers: column.buffers.iter().map(start).collect(),
        children: children.collect(),
        _arrays: column.buffers,
    });
    Data {
        length: column.length as i64,
        null_count: column.missing as i64,
        offset: 0,
        n_buffers: parts.buffers.len() as i64,
        n_children: parts.children.len() as i64,
        buffers: parts.buffers.as_mut_ptr(),
        children: parts.children.as_mut_ptr(),
        dictionary: ptr::null_mut(),
        release: Some(release_data),
        private_data: Box::into_raw(parts).cast(),
    }
}

/// # Safety
/// `schema` comes from [`schema`], and nobody has released it.
unsafe extern "C" fn release_schema(schema: *mut Schema) {
    // SAFETY: the parts are those that `schema` has made. Whoever took a child away has set its `release` to None.
    unsafe {
        let parts = Box::from_raw((*schema).private_data.cast::<SchemaParts>());
        for &child in &parts.children {
            if let Some(release) = (*child).release {
                release(child);
            }
            drop(Box::from_raw(child));
        }
        (*schema).release = None;
    }
}

/// # Safety
/// `data` comes from [`data`], and nobody has released it.
unsafe extern "C" fn release_data(data: *mut Data) {
    // SAFETY: as in `release_schema`.
    unsafe {
        let parts = Box::from_raw((*data).private_data.cast::<DataParts>());
        for &child in &parts.children {
            if let Some(release) = (*child).release {
                release(child);
            }
            drop(Box::from_raw(child));
        }
        (*data).release = None;
    }
}

/// What a capsule holds. If nobody takes it out, it goes away with the capsule.
struct OwnedSchema(Schema);
struct OwnedData(Data);

// SAFETY: they own all that they point to, which any thread may read and release.
unsafe impl Send for OwnedSchema {}
// SAFETY: as above.
unsafe impl Send for OwnedData {}

impl Drop for OwnedSchema {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            // SAFETY: nobody has released it.
            unsafe { release(&raw mut self.0) };
        }
    }
}

impl Drop for OwnedData {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            // SAFETY: nobody has released it.
            unsafe { release(&raw mut self.0) };
        }
    }
}

/// The capsules that the method `__arrow_c_array__` of an object returns, for rows or any other column. They hold the
/// column, which goes to whoever takes it out of them.
fn capsules(py: Python<'_>, column: Column) -> PyResult<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)> {
    let schema = PyCapsule::new_with_value(py, OwnedSchema(schema(&column)), SCHEMA)?;
    let data = PyCapsule::new_with_value(py, OwnedData(data(column)), DATA)?;
    Ok((schema, data))
}

/// Rows for any library that knows the C data interface of Arrow. It can be taken over once.
#[pyclass(frozen, module = "bolide")]
pub struct Batch(Mutex<Option<Column>>);

impl Batch {
    /// Rows are a column whose type is made of the columns of a table.
    pub fn new(rows: Column) -> Batch {
        Batch(Mutex::new(Some(rows)))
    }
}

#[pymethods]
impl Batch {
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        // Arrow lets a producer ignore what it cannot do.
        let _ = requested_schema;
        let rows = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        let taken = || PyRuntimeError::new_err("somebody has taken these rows already");
        capsules(py, rows.ok_or_else(taken)?)
    }
}

/// Tensors as the columns of a table: each has one number for each row, or a list of numbers. Arrow uses them where
/// they are, apart from truth values, which it wants as bits.
///
/// It is None if there is any reason to look at the tensors one by one: they do not all have the same number of rows,
/// or Arrow has no type for the numbers, or one of them has gaps, needs its history, or is not in the memory of the
/// CPU.
#[pyfunction]
pub fn tensors_to_arrow(tensors: &Bound<'_, PyDict>) -> PyResult<Option<Batch>> {
    let (mut columns, mut rows) = (Vec::with_capacity(tensors.len()), None);
    for (name, tensor) in tensors {
        let Some((column, length)) = View::of(&tensor)
            .ok()
            .and_then(|view| column_of(name.extract().ok()?, view))
        else {
            return Ok(None);
        };
        if *rows.get_or_insert(length) != length {
            return Ok(None);
        }
        columns.push(column);
    }
    Ok(rows.map(|rows| Batch::new(Column::rows(columns, rows))))
}

/// The numbers of a tensor as a column, and how many rows it has.
fn column_of(name: String, view: View) -> Option<(Column, usize)> {
    let (dtype, shape) = (view.dtype(), view.shape().to_vec());
    let (rows, width) = match shape[..] {
        [rows] => (rows, None),
        [rows, width] if width > 0 => (rows, Some(width)),
        _ => return None,
    };
    let format = arrow::format(dtype)?;
    let values = if dtype == DType::Bool {
        arrow::pack(view.bytes().ok()?).ok()?
    } else {
        view.into_array().ok()?
    };
    let column = Column {
        name,
        format: format.into(),
        notes: Vec::new(),
        length: rows * width.unwrap_or(1),
        missing: 0,
        buffers: vec![None, Some(values)],
        children: Vec::new(),
    };
    let column = match width {
        Some(width) => column.in_lists_of(width, rows),
        None => column,
    };
    Some((column, rows))
}

/// Rows that an object of another library lends us.
pub struct LentRows<'py> {
    schema: Bound<'py, PyAny>,
    data: Bound<'py, PyAny>,
}

impl<'py> LentRows<'py> {
    /// The rows of any object with the method `__arrow_c_array__`. Without one, it is a `TypeError`.
    pub fn of(object: &Bound<'py, PyAny>) -> PyResult<LentRows<'py>> {
        let Some(ask) = object.getattr_opt(intern!(object.py(), "__arrow_c_array__"))? else {
            let text = format!("{} has no rows for Arrow", object.get_type().name()?);
            return Err(PyTypeError::new_err(text));
        };
        let answer = ask.call0()?;
        let answer = answer.cast::<PyTuple>()?;
        Ok(LentRows {
            schema: answer.get_item(0)?,
            data: answer.get_item(1)?,
        })
    }

    /// The number of rows, and their columns.
    pub fn columns(&self) -> PyResult<(usize, Vec<Lent<'_>>)> {
        let schema = pointer(&self.schema, SCHEMA)?.cast::<Schema>();
        let data = pointer(&self.data, DATA)?.cast::<Data>();
        // SAFETY: the names of the capsules say what is in them, and it stays there as long as they do. The library
        // that has made them promises that all pointers and lengths are right.
        unsafe {
            let (schema, data) = (&*schema, &*data);
            if schema.release.is_none() || data.release.is_none() {
                return Err(PyValueError::new_err("somebody has taken these rows already"));
            }
            // One with rows that are missing as a whole is a column as well.
            let rows_there = list(data.buffers, data.n_buffers as usize).first();
            let all_there = data.null_count == 0 || rows_there.is_none_or(|bits| bits.is_null());
            if CStr::from_ptr(schema.format) != c"+s" || !all_there {
                return Err(PyTypeError::new_err("this is one column, and no table"));
            }
            if schema.n_children != data.n_children {
                return Err(PyValueError::new_err("the columns do not fit to their names"));
            }
            let (first, rows) = (data.offset as usize, data.length as usize);
            let schemas = list(schema.children, schema.n_children as usize);
            let columns = schemas.iter().zip(list(data.children, data.n_children as usize));
            let lend = |(&schema, &data): (&*mut Schema, &*mut Data)| lend(&*schema, &*data, first, rows);
            Ok((rows, columns.map(lend).collect::<PyResult<_>>()?))
        }
    }
}

fn pointer(capsule: &Bound<'_, PyAny>, name: &CStr) -> PyResult<*mut c_void> {
    // SAFETY: Python checks the type and the name of the capsule.
    let pointer = unsafe { ffi::PyCapsule_GetPointer(capsule.as_ptr(), name.as_ptr()) };
    if pointer.is_null() {
        return Err(PyErr::fetch(capsule.py()));
    }
    Ok(pointer)
}

/// # Safety
/// If there is anything in it, `start` points to so many values, which nobody changes for as long as `'a`.
unsafe fn list<'a, T>(start: *const T, count: usize) -> &'a [T] {
    if count == 0 || start.is_null() {
        return &[];
    }
    // SAFETY: the caller promises it.
    unsafe { slice::from_raw_parts(start, count) }
}

/// The column for some rows of a table.
///
/// # Safety
/// `schema` and `data` belong together, follow the rules of Arrow, and stay for as long as `'a`.
unsafe fn lend<'a>(schema: &'a Schema, data: &'a Data, first: usize, rows: usize) -> PyResult<Lent<'a>> {
    let wrong = || PyValueError::new_err("a column has not what Arrow says that it has");
    if data.length < (first + rows) as i64 {
        return Err(wrong());
    }
    let first = data.offset as usize + first;
    let end = first + rows;
    // SAFETY: the caller promises that there are as many buffers as the type needs, with values up to the end.
    unsafe {
        let name = if schema.name.is_null() {
            ""
        } else {
            CStr::from_ptr(schema.name).to_str().map_err(|_| wrong())?
        };
        let format = CStr::from_ptr(schema.format).to_str().map_err(|_| wrong())?;
        let buffers = list(data.buffers, data.n_buffers as usize);
        let bytes = |i: usize, count: usize| {
            let start = *buffers.get(i).ok_or_else(wrong)?;
            if start.is_null() && count > 0 {
                return Err(wrong());
            }
            Ok(list::<u8>(start.cast(), count))
        };
        // Where texts and lists begin, and how much there is of what they consist of.
        let starts = |is_long: bool| {
            // A column without rows may have no starts.
            if rows == 0 {
                return Ok((Starts::Short(&[]), 0));
            }
            let starts = if is_long {
                Starts::Long(bytes(1, (end + 1) * 8)?)
            } else {
                Starts::Short(bytes(1, (end + 1) * 4)?)
            };
            Ok::<_, PyErr>((starts, starts.get(end).ok_or_else(wrong)?))
        };
        // The values in lists, of which there are at least so many.
        let items = |count: usize| {
            let schemas = list(schema.children, schema.n_children as usize);
            let (&[schema], &[data]) = (schemas, list(data.children, data.n_children as usize)) else {
                return Err(wrong());
            };
            lend(&*schema, &*data, 0, count)
        };
        let valid = match buffers.first() {
            Some(bits) if !bits.is_null() && data.null_count != 0 => Some(bytes(0, end.div_ceil(8))?),
            _ => None,
        };
        let values = match (format, arrow::dtype(format)) {
            _ if !schema.dictionary.is_null() => Values::Others,
            (_, Some(DType::Bool)) => Values::Numbers(DType::Bool, bytes(1, end.div_ceil(8))?),
            (_, Some(dtype)) => Values::Numbers(dtype, bytes(1, end * dtype.size())?),
            ("u" | "z" | "U" | "Z", _) => {
                let (starts, size) = starts(matches!(format, "U" | "Z"))?;
                Values::Texts(Texts {
                    starts,
                    bytes: bytes(2, size)?,
                    is_utf8: matches!(format, "u" | "U"),
                })
            }
            ("+l" | "+L", _) => {
                let (starts, size) = starts(format == "+L")?;
                let items = Box::new(items(size)?);
                Values::Lists { starts, items }
            }
            (_, None) if format.starts_with("+w:") => {
                let size = format[3..].parse().map_err(|_| wrong())?;
                let items = Box::new(items(end.checked_mul(size).ok_or_else(wrong)?)?);
                Values::Fixed { size, items }
            }
            _ => Values::Others,
        };
        Ok(Lent {
            name,
            first,
            length: rows,
            valid,
            values,
        })
    }
}
