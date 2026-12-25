//! The functions for Python. The package torchfits is built on them, and checks what its users ask for.

use std::collections::HashMap;
use std::ffi::c_int;
use std::sync::Arc;

use bolide_base::files::Fact;
use bolide_base::lock::Lock;
use bolide_base::{Error, Version};
use bolide_compat::cards as raw;
use pyo3::exceptions::{PyMemoryError, PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyInt, PyList, PyString, PyTuple, PyType};
use pyo3::{IntoPyObjectExt, ffi, intern};

use crate::cards::{self, Entry, Value};
use crate::{Fits, Hdu, Kind, about, names};

/// Adds the functions for FITS files to a module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Metadata>()?;
    module.add_function(wrap_pyfunction!(check_open_name, module)?)?;
    module.add_function(wrap_pyfunction!(is_plain, module)?)?;
    module.add_function(wrap_pyfunction!(split_value, module)?)?;
    module.add_function(wrap_pyfunction!(type_value, module)?)?;
    module.add_function(wrap_pyfunction!(parse_header, module)?)?;
    module.add_function(wrap_pyfunction!(read_header, module)?)?;
    module.add_function(wrap_pyfunction!(read_header_dict, module)?)?;
    module.add_function(wrap_pyfunction!(read_header_string, module)?)?;
    module.add_function(wrap_pyfunction!(read_header_and_version, module)?)?;
    module.add_function(wrap_pyfunction!(find_hdu, module)?)?;
    module.add_function(wrap_pyfunction!(read_num_hdus, module)?)?;
    module.add_function(wrap_pyfunction!(read_hdu_type, module)?)?;
    module.add_function(wrap_pyfunction!(read_nrows, module)?)?;
    module.add_function(wrap_pyfunction!(read_colnames, module)?)?;
    module.add_function(wrap_pyfunction!(read_table_info, module)?)?;
    module.add_function(wrap_pyfunction!(read_keys, module)?)?;
    module.add_function(wrap_pyfunction!(read_shape, module)?)
}

/// What Python raises. The users of torchfits have always caught a `RuntimeError` for everything about a file.
pub fn raised(error: Error) -> PyErr {
    match error {
        Error::Argument(text) => PyValueError::new_err(text),
        Error::Unsupported(text) => PyNotImplementedError::new_err(text),
        Error::Memory(text) => PyMemoryError::new_err(text),
        Error::File(text) | Error::Missing(text) | Error::Forbidden(text) | Error::Internal(text) => {
            PyRuntimeError::new_err(text)
        }
    }
}

/// Do something without Python, so that other threads of the caller go on meanwhile.
fn away<T: Send>(py: Python<'_>, work: impl FnOnce() -> bolide_base::Result<T> + Send) -> PyResult<T> {
    py.detach(work).map_err(raised)
}

fn hdu_of(py: Python<'_>, path: &str, hdu: i64, reader: &str) -> PyResult<Arc<Hdu>> {
    away(py, || Fits::open(path)?.hdu(hdu, reader))
}

/// Raises `ValueError` for a name that asks for more than a file, an extension and the section of an image.
#[pyfunction]
fn check_open_name(filename: &str) -> PyResult<()> {
    names::parse(filename).map(drop).map_err(raised)
}

/// Whether something is the path of a file on disk and nothing more, so that no other way to read it has to be tried.
#[pyfunction]
fn is_plain(filename: &Bound<'_, PyAny>) -> bool {
    let text = filename.cast_exact::<PyString>().ok().and_then(|text| text.to_str().ok());
    text.is_some_and(names::is_plain)
}

/// The value and the comment in the text behind the `=` of a card, both as text.
#[pyfunction]
fn split_value(text: &str) -> (&str, &str) {
    cards::split(text)
}

/// The value that `text` stands for on a card of `keyword`, and whether it is a string that ends with the `&` that lets
/// it go on on the next card.
#[pyfunction]
fn type_value<'py>(py: Python<'py>, text: &str, keyword: &str) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let (value, goes_on) = cards::value(text, keyword);
    Ok((python_value(py, &value)?, goes_on))
}

/// An HDU by its number or its name.
#[derive(FromPyObject)]
enum Which {
    Number(i64),
    Name(String),
}

impl Which {
    fn number(&self, fits: &Fits) -> bolide_base::Result<i64> {
        match self {
            Which::Number(number) => Ok(*number),
            Which::Name(name) => fits.find(name),
        }
    }
}

/// (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns), as `os.stat` gives them.
type VersionTuple = (u64, u64, u64, i64, i64);

fn version_tuple(version: Option<Version>) -> Option<VersionTuple> {
    version.map(|v| (v.device, v.inode, v.size, v.modified_ns, v.changed_ns))
}

fn read_text(py: Python<'_>, filename: &str, hdu: &Which) -> PyResult<(String, Option<VersionTuple>)> {
    away(py, || {
        let fits = Fits::open(filename)?;
        let hdu = fits.hdu(hdu.number(&fits)?, "read_header_string")?;
        Ok((cards::text(hdu.header.cards()), version_tuple(fits.version())))
    })
}

fn python_value<'py>(py: Python<'py>, value: &Value<'_>) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Value::Nothing => Ok(py.None().into_bound(py)),
        Value::Logical(value) => value.into_bound_py_any(py),
        Value::Integer(value) => value.into_bound_py_any(py),
        Value::Large(text) => py.get_type::<PyInt>().call1((*text,)),
        Value::Real(value) => value.into_bound_py_any(py),
        Value::Complex(real, imaginary) => PyComplex::from_doubles(py, *real, *imaginary).into_bound_py_any(py),
        Value::Text(text) => text.into_bound_py_any(py),
    }
}

/// The function behind `__new__` of a type that is written in C.
fn new_of(class: &Bound<'_, PyType>) -> PyResult<ffi::newfunc> {
    // SAFETY: the slot holds a function of this type or nothing.
    let new = unsafe {
        let slot = ffi::PyType_GetSlot(class.as_type_ptr(), ffi::Py_tp_new);
        std::mem::transmute::<*mut std::ffi::c_void, Option<ffi::newfunc>>(slot)
    };
    new.ok_or_else(|| PyRuntimeError::new_err("a type without __new__"))
}

/// Makes tuples of a subclass, such as `Card`, without its `__new__`, which is written in Python.
struct Maker<'py> {
    class: Bound<'py, PyType>,
    new: ffi::newfunc,
}

impl<'py> Maker<'py> {
    fn new(class: Bound<'py, PyType>) -> PyResult<Maker<'py>> {
        let tuple = class.py().get_type::<PyTuple>();
        if !class.is_subclass(&tuple)? {
            return Err(PyValueError::new_err("a card has to be a tuple"));
        }
        Ok(Maker {
            class,
            new: new_of(&tuple)?,
        })
    }

    fn make(&self, card: (&Bound<'py, PyAny>, &Bound<'py, PyAny>, &Bound<'py, PyAny>)) -> PyResult<Bound<'py, PyAny>> {
        let py = self.class.py();
        let arguments = (card.into_pyobject(py)?,).into_pyobject(py)?;
        // SAFETY: this is how Python itself calls `tuple.__new__(class, card)`.
        unsafe {
            let made = (self.new)(self.class.as_type_ptr(), arguments.as_ptr(), std::ptr::null_mut());
            Bound::from_owned_ptr_or_err(py, made)
        }
    }
}

/// Append the cards of a header to a list, and set what they say in a mapping. A keyword that is there twice shows its
/// first value, and `COMMENT` and `HISTORY` show their last line.
fn fill<'py>(text: &str, class: Bound<'py, PyType>, mapping: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyList>> {
    let (py, maker) = (class.py(), Maker::new(class)?);
    let (out, empty) = (PyList::empty(py), PyString::new(py, "").into_any());
    for card in cards::read(text) {
        let Entry {
            key: name,
            value,
            comment,
        } = card.entry();
        let (key, value) = (PyString::new(py, name).into_any(), python_value(py, &value)?);
        let comment = if comment.is_empty() {
            empty.clone()
        } else {
            PyString::new(py, &comment).into_any()
        };
        out.append(maker.make((&key, &value, &comment))?)?;
        // This is a method of dict, and not the one that a subclass has.
        // SAFETY: all three objects are alive, and `mapping` is a dict.
        let failed = unsafe {
            if cards::shows_last(name) {
                ffi::PyDict_SetItem(mapping.as_ptr(), key.as_ptr(), value.as_ptr())
            } else {
                set_default(mapping, &key, &value)
            }
        };
        if failed < 0 {
            return Err(PyErr::fetch(py));
        }
    }
    Ok(out)
}

/// # Safety
/// `mapping` has to be a dict, which its type says.
unsafe fn set_default(mapping: &Bound<'_, PyDict>, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> c_int {
    // SAFETY: the objects are alive.
    unsafe {
        match ffi::PyDict_Contains(mapping.as_ptr(), key.as_ptr()) {
            0 => ffi::PyDict_SetItem(mapping.as_ptr(), key.as_ptr(), value.as_ptr()),
            known => known.min(0),
        }
    }
}

/// The cards of a header text as a list of `card`, a subclass of tuple for (keyword, value, comment). `mapping` gets the
/// value for each keyword.
#[pyfunction]
fn parse_header<'py>(
    text: &str,
    card: Bound<'py, PyType>,
    mapping: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyList>> {
    if text.is_ascii() {
        return fill(text, card, mapping);
    }
    // The same number of characters, because cards are counted in them.
    let text: String = text.chars().map(|c| if c.is_ascii() { c } else { ' ' }).collect();
    fill(&text, card, mapping)
}

/// The headers of a file that somebody asked for, as objects of Python.
#[derive(Default)]
struct Parsed(Lock<HashMap<usize, (Py<PyDict>, Py<PyList>)>>);

impl Fact for Parsed {
    fn memory(&self) -> usize {
        // The cards are not counted, because that needs Python. A usual header has some hundred.
        self.0.lock().len() * 50_000
    }
}

/// An HDU by its number or its name, as an object of `header`: a dict with the list of its cards as `_cards`, and the
/// number of its changes as `_version`.
#[pyfunction]
fn read_header<'py>(
    py: Python<'py>,
    filename: &str,
    hdu: Which,
    header: &Bound<'py, PyType>,
    card: Bound<'py, PyType>,
) -> PyResult<Bound<'py, PyAny>> {
    let (fits, hdu) = away(py, || {
        let fits = Fits::open(filename)?;
        let hdu = fits.hdu(hdu.number(&fits)?, "read_header")?;
        Ok((fits, hdu))
    })?;
    let parsed = fits.file().map(|file| file.known::<Parsed>());
    let kept = parsed.as_ref().and_then(|parsed| {
        let parsed = parsed.0.lock();
        let (mapping, cards) = parsed.get(&hdu.index)?;
        Some((mapping.clone_ref(py).into_bound(py), cards.clone_ref(py).into_bound(py)))
    });
    let (mapping, cards) = match kept {
        Some(kept) => kept,
        None => {
            let mapping = PyDict::new(py);
            let cards = fill(&cards::text(hdu.header.cards()), card, &mapping)?;
            if let Some(parsed) = parsed {
                let kept = (mapping.clone().unbind(), cards.clone().unbind());
                let old = parsed.0.lock().insert(hdu.index, kept);
                drop(old);
            }
            (mapping, cards)
        }
    };
    // The caller can change what it gets, so it gets a copy.
    let new = new_of(&py.get_type::<PyDict>())?;
    let empty = PyTuple::empty(py);
    // SAFETY: `new` is `dict.__new__`, and this is how Python calls it for a subclass.
    let out = unsafe {
        header
            .is_subclass_of::<PyDict>()?
            .then_some(())
            .ok_or_else(|| PyValueError::new_err("a header has to be a dict"))?;
        let made = new(header.as_type_ptr(), empty.as_ptr(), std::ptr::null_mut());
        Bound::from_owned_ptr_or_err(py, made)?
    };
    // SAFETY: both are dicts that are alive.
    if unsafe { ffi::PyDict_Update(out.as_ptr(), mapping.as_ptr()) } < 0 {
        return Err(PyErr::fetch(py));
    }
    out.setattr(intern!(py, "_version"), 0)?;
    out.setattr(intern!(py, "_cards"), cards.get_slice(0, cards.len()))?;
    Ok(out)
}

/// All cards of a header as text, without types: (keyword, value, comment).
fn card_texts(hdu: &Hdu) -> Vec<(String, String, String)> {
    let texts = hdu.header.cards().iter().filter_map(|card| {
        let text = raw::text(card);
        let name = raw::name(text);
        let (value, comment) = raw::parse(text).ok()?;
        raw::check_text(name).ok()?;
        if name.is_empty() {
            return (text.len() > 8).then(|| (String::new(), about::printable(&text[8..]), String::new()));
        }
        let mut value = about::printable(&value);
        if value.starts_with('\'') && value.len() >= 2 && value.ends_with('\'') {
            value = value[1..value.len() - 1].trim_end_matches(' ').replace("''", "'");
        }
        let mut comment = about::printable(comment);
        if cards::shows_last(&String::from_utf8_lossy(name)) && value.is_empty() {
            value = std::mem::take(&mut comment);
        }
        let name: String = name
            .iter()
            .map(|&c| if c.is_ascii() { c as char } else { ' ' })
            .collect();
        Some((name.trim_end_matches(' ').to_owned(), value, comment))
    });
    texts.collect()
}

#[pyfunction]
fn read_header_dict(py: Python<'_>, filename: &str, hdu_num: i64) -> PyResult<Vec<(String, String, String)>> {
    Ok(card_texts(&*hdu_of(py, filename, hdu_num, "read_header_dict")?))
}

/// The text of a header, with 80 characters for each card.
#[pyfunction]
fn read_header_string(py: Python<'_>, filename: &str, hdu_num: i64) -> PyResult<String> {
    Ok(read_text(py, filename, &Which::Number(hdu_num))?.0)
}

#[pyfunction]
fn read_header_and_version(py: Python<'_>, filename: &str, hdu: Which) -> PyResult<(String, Option<VersionTuple>)> {
    read_text(py, filename, &hdu)
}

/// The number of the first HDU with this EXTNAME or HDUNAME.
#[pyfunction]
fn find_hdu(py: Python<'_>, filename: &str, name: &str) -> PyResult<i64> {
    away(py, || Fits::open(filename)?.find(name))
}

#[pyfunction]
fn read_num_hdus(py: Python<'_>, filename: &str) -> PyResult<usize> {
    away(py, || Fits::open(filename)?.count())
}

#[pyfunction]
fn read_hdu_type(py: Python<'_>, filename: &str, hdu_num: i64) -> PyResult<&'static str> {
    Ok(about::kind(&*hdu_of(py, filename, hdu_num, "read_hdu_type")?))
}

#[pyfunction]
fn read_nrows(py: Python<'_>, filename: &str, hdu_num: i64) -> PyResult<i64> {
    let hdu = hdu_of(py, filename, hdu_num, "read_nrows")?;
    about::rows(&hdu, "read_nrows").map_err(raised)
}

#[pyfunction]
fn read_colnames(py: Python<'_>, filename: &str, hdu_num: i64) -> PyResult<Vec<String>> {
    let hdu = hdu_of(py, filename, hdu_num, "read_colnames")?;
    Ok(about::columns(&hdu, "read_colnames").map_err(raised)?.names)
}

fn table_info<'py>(py: Python<'py>, hdu: &Hdu) -> PyResult<Bound<'py, PyDict>> {
    let rows = about::rows(hdu, "read_nrows").map_err(raised)?;
    let columns = about::columns(hdu, "read_table_info").map_err(raised)?;
    let out = PyDict::new(py);
    out.set_item(intern!(py, "nrows"), rows)?;
    out.set_item(intern!(py, "colnames"), columns.names)?;
    out.set_item(intern!(py, "tforms"), columns.formats)?;
    Ok(out)
}

/// `nrows`, `colnames` and `tforms` of a table.
#[pyfunction]
fn read_table_info<'py>(py: Python<'py>, filename: &str, hdu_num: i64) -> PyResult<Bound<'py, PyDict>> {
    table_info(py, &*hdu_of(py, filename, hdu_num, "read_table_info")?)
}

fn keywords<'py>(py: Python<'py>, hdu: &Hdu, keys: &[String], missing_ok: bool) -> PyResult<Bound<'py, PyDict>> {
    let text = cards::text(hdu.header.cards());
    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
    let out = PyDict::new(py);
    for (key, entry) in about::keywords(&text, &keys, missing_ok).map_err(raised)? {
        out.set_item(key, python_value(py, &entry.value)?)?;
    }
    Ok(out)
}

/// The values of some keywords, as `read_header` shows them. Small letters find capitals if nothing else has the name.
#[pyfunction]
#[pyo3(signature = (filename, hdu_num, keys, missing_ok=false))]
fn read_keys<'py>(
    py: Python<'py>,
    filename: &str,
    hdu_num: i64,
    keys: Vec<String>,
    missing_ok: bool,
) -> PyResult<Bound<'py, PyDict>> {
    keywords(py, &*hdu_of(py, filename, hdu_num, "read_keys")?, &keys, missing_ok)
}

/// BITPIX and the shape of an image, in the order of a tensor, which is the reverse of NAXISn.
#[pyfunction]
fn read_shape<'py>(py: Python<'py>, filename: &str, hdu_num: i64) -> PyResult<(i32, Bound<'py, PyTuple>)> {
    let hdu = hdu_of(py, filename, hdu_num, "read_shape")?;
    let (bitpix, axes) = about::image(&hdu).map_err(raised)?;
    let shape: Vec<_> = axes.iter().rev().copied().collect();
    Ok((bitpix, PyTuple::new(py, shape)?))
}

/// A file for questions about its HDUs, which needs no PyTorch.
///
/// The order of the axes differs between two methods: `shape()` has that of a tensor, and `image_info()` that of
/// NAXISn, as the header has it.
#[pyclass(frozen, module = "bolide")]
struct Metadata(std::sync::Mutex<Option<Fits>>);

impl Metadata {
    fn fits(&self) -> PyResult<Fits> {
        let fits = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        fits.ok_or_else(|| PyRuntimeError::new_err("FitsReader is closed"))
    }

    fn at(&self, py: Python<'_>, hdu: i64) -> PyResult<Arc<Hdu>> {
        let fits = self.fits()?;
        let found = py.detach(|| fits.hdu(hdu, ""));
        found.map_err(|_| PyRuntimeError::new_err("Could not move to HDU"))
    }
}

#[pymethods]
impl Metadata {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Metadata> {
        Ok(Metadata(std::sync::Mutex::new(Some(away(py, || Fits::open(path))?))))
    }

    fn num_hdus(&self, py: Python<'_>) -> PyResult<usize> {
        let fits = self.fits()?;
        away(py, || fits.count())
    }

    fn hdu_type(&self, py: Python<'_>, hdu: i64) -> PyResult<&'static str> {
        Ok(about::kind(&*self.at(py, hdu)?))
    }

    /// The shape of a tensor: NAXISn in reverse order. `image_info()` has them in the order of the header.
    fn shape(&self, py: Python<'_>, hdu: i64) -> PyResult<Vec<i64>> {
        let hdu = self.at(py, hdu)?;
        if !hdu.is_image() {
            return Err(PyRuntimeError::new_err("Could not read image dimensions"));
        }
        if hdu.axes.len() > 9 {
            about::image(&hdu).map_err(raised)?;
        }
        Ok(hdu.axes.iter().rev().copied().collect())
    }

    fn bitpix(&self, py: Python<'_>, hdu: i64) -> PyResult<i32> {
        let hdu = self.at(py, hdu)?;
        hdu.is_image()
            .then_some(hdu.bitpix)
            .ok_or_else(|| PyRuntimeError::new_err("Could not read image type"))
    }

    fn nrows(&self, py: Python<'_>, hdu: i64) -> PyResult<i64> {
        about::rows(&*self.at(py, hdu)?, "read_nrows").map_err(raised)
    }

    fn colnames(&self, py: Python<'_>, hdu: i64) -> PyResult<Vec<String>> {
        Ok(about::columns(&*self.at(py, hdu)?, "read_colnames")
            .map_err(raised)?
            .names)
    }

    fn table_info<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<Bound<'py, PyDict>> {
        table_info(py, &*self.at(py, hdu)?)
    }

    fn keywords<'py>(&self, py: Python<'py>, hdu: i64, keys: Vec<String>) -> PyResult<Bound<'py, PyDict>> {
        keywords(py, &*self.at(py, hdu)?, &keys, false)
    }

    fn header(&self, py: Python<'_>, hdu: i64) -> PyResult<Vec<(String, String, String)>> {
        Ok(card_texts(&*self.at(py, hdu)?))
    }

    fn header_text(&self, py: Python<'_>, hdu: i64) -> PyResult<String> {
        Ok(cards::text(self.at(py, hdu)?.header.cards()))
    }

    /// Whether the values differ from the stored numbers, whether the header could be read, BSCALE and BZERO.
    fn scale_info(&self, py: Python<'_>, hdu: i64) -> PyResult<(bool, bool, f64, f64)> {
        let hdu = self.at(py, hdu)?;
        about::image(&hdu).map_err(raised)?;
        let scale = about::scale(&hdu);
        Ok((scale.changes, scale.is_sound, scale.scale, scale.zero))
    }

    /// (bitpix, naxis, (NAXIS1 .. NAXISn)) in the order of the header, which is not that of a tensor.
    fn image_info<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<(i32, usize, Bound<'py, PyTuple>)> {
        let hdu = self.at(py, hdu)?;
        let (bitpix, axes) = about::image(&hdu).map_err(raised)?;
        Ok((bitpix, axes.len(), PyTuple::new(py, axes)?))
    }

    fn is_compressed_image(&self, py: Python<'_>, hdu: i64) -> PyResult<bool> {
        Ok(self.at(py, hdu)?.kind == Kind::CompressedImage)
    }

    fn close(&self) {
        *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn closed(&self) -> bool {
        self.fits().is_err()
    }

    fn __enter__(this: PyRef<'_, Self>) -> PyRef<'_, Self> {
        this
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyTuple>) -> bool {
        self.close();
        false
    }

    fn __repr__(&self) -> &'static str {
        if self.closed() {
            "<torchfits._core.Metadata closed>"
        } else {
            "<torchfits._core.Metadata open>"
        }
    }
}
