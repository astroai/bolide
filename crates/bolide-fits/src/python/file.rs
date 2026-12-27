//! A file that stays open.

use std::hash::Hash;
use std::sync::Arc;

use bolide_base::{Error, pool};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::headers::{card_texts, keywords, table_info};
use super::images::give;
use super::tables::Table;
use super::{VersionTuple, away, from_files, raised, version_tuple};
use crate::{Fits, Hdu, Held, Kind, Which, about, cards, images};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFile>()
}

/// An open file, whatever its name leads to later. If another program writes to it, the next call sees that.
///
/// The order of the axes differs between two methods: `shape()` has that of a tensor, and `image_info()` that of
/// NAXISn, as the header has it.
#[pyclass(frozen, name = "FitsFile", module = "bolide")]
struct PyFile {
    held: Held,
    name: String,
}

impl PyFile {
    /// Make something of the file as it is now, without Python.
    fn with<T: Hash + Send>(
        &self,
        py: Python<'_>,
        work: impl FnMut(&Fits) -> bolide_base::Result<T> + Send,
    ) -> PyResult<T> {
        away(py, || self.held.make("FITSFile is closed", work))
    }

    fn at(&self, py: Python<'_>, hdu: i64) -> PyResult<Arc<Hdu>> {
        self.with(py, |fits| {
            let found = fits.hdu(hdu, "");
            found.map_err(|_| Error::File("Could not move to HDU".into()))
        })
    }
}

#[pymethods]
impl PyFile {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<PyFile> {
        Ok(PyFile {
            held: Held::new(from_files(py, || Fits::open(path))?, path),
            name: path.to_owned(),
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)` of the file, or None if it is in memory.
    fn version(&self, py: Python<'_>) -> PyResult<Option<VersionTuple>> {
        self.with(py, |fits| Ok(version_tuple(fits.version())))
    }

    /// Whether the file is compressed as a whole, with gzip or something else.
    fn is_packed(&self, py: Python<'_>) -> PyResult<bool> {
        self.with(py, |fits| Ok(fits.is_packed()))
    }

    /// The number of the HDU to read if nobody says which one, or None if no HDU has any data.
    fn first_with_data(&self, py: Python<'_>) -> PyResult<Option<i64>> {
        self.with(py, about::first_with_data)
    }

    /// The number of the first HDU with this name.
    fn find(&self, py: Python<'_>, name: &str) -> PyResult<i64> {
        self.with(py, |fits| fits.find(name))
    }

    /// The pixels of an image, or with `raw` the numbers in the file, without BSCALE and BZERO.
    #[pyo3(signature = (hdu, *, raw=false))]
    fn read_image<'py>(&self, py: Python<'py>, hdu: i64, raw: bool) -> PyResult<Bound<'py, PyAny>> {
        let array = self.with(py, |fits| {
            images::read_whole(&*fits.image(hdu)?, raw, pool::available())
        })?;
        give(py, array)
    }

    /// The pixels from (x1, y1) to (x2, y2), without the last row and column, or as many of them as the image has.
    fn read_window<'py>(
        &self,
        py: Python<'py>,
        hdu: i64,
        x1: i64,
        y1: i64,
        x2: i64,
        y2: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let array = self.with(py, |fits| images::read_window(&*fits.image(hdu)?, [x1, y1, x2, y2]))?;
        give(py, array)
    }

    fn num_hdus(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, Fits::count)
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

    fn colnames<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            py,
            &about::columns(&*self.at(py, hdu)?, "read_colnames")
                .map_err(raised)?
                .names,
        )
    }

    fn table_info<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<Bound<'py, PyDict>> {
        table_info(py, &*self.at(py, hdu)?)
    }

    fn keywords<'py>(&self, py: Python<'py>, hdu: i64, keys: Vec<String>) -> PyResult<Bound<'py, PyDict>> {
        keywords(py, &*self.at(py, hdu)?, &keys, false)
    }

    /// A table of the file. It stays open when this file is closed.
    fn table(&self, py: Python<'_>, hdu: i64) -> PyResult<Table> {
        let fits = self.with(py, |fits| fits.table(hdu).map(|_| fits.clone()))?;
        Ok(Table::of(fits, &self.name, Which::Number(hdu), hdu))
    }

    /// The values of the keywords as text. A keyword with several cards has the value of the last one.
    fn header_values<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<Bound<'py, PyDict>> {
        let values = PyDict::new(py);
        for (name, value, _comment) in card_texts(&*self.at(py, hdu)?) {
            values.set_item(name, value)?;
        }
        Ok(values)
    }

    fn header_text(&self, py: Python<'_>, hdu: i64) -> PyResult<String> {
        Ok(cards::whole_text(self.at(py, hdu)?.header.cards()))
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
        self.held.close();
    }

    #[getter]
    fn closed(&self) -> bool {
        self.held.is_closed()
    }

    fn __enter__(this: PyRef<'_, Self>) -> PyRef<'_, Self> {
        this
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyTuple>) -> bool {
        self.close();
        false
    }

    fn __repr__(&self) -> String {
        let state = if self.closed() { "closed" } else { "open" };
        format!("<FitsFile {:?}, {state}>", self.name)
    }
}
