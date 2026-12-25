//! The C data interface of Arrow: <https://arrow.apache.org/docs/format/CDataInterface.html>

use std::ffi::{CString, c_char, c_void};
use std::ptr;

use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use crate::Array;
use crate::arrow::Column;

const NULLABLE: i64 = 2;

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
pub fn capsules(py: Python<'_>, column: Column) -> PyResult<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)> {
    let schema = PyCapsule::new_with_value(py, OwnedSchema(schema(&column)), c"arrow_schema")?;
    let data = PyCapsule::new_with_value(py, OwnedData(data(column)), c"arrow_array")?;
    Ok((schema, data))
}
