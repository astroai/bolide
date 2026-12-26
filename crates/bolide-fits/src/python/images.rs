//! Images as tensors.

use std::cell::Cell;

use bolide_base::python::{Library, View};
use bolide_base::{Array, Error, pool};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyString, PyTuple, PyType};
use pyo3::wrap_pyfunction;

use super::away;
use super::headers::Headers;
use crate::images::{self, Cutouts};
use crate::{Fits, Held, Which};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ImageReader>()?;
    module.add_function(wrap_pyfunction!(set_library, module)?)?;
    module.add_function(wrap_pyfunction!(read_image, module)?)?;
    module.add_function(wrap_pyfunction!(read_if_image, module)?)?;
    module.add_function(wrap_pyfunction!(read_window, module)?)?;
    module.add_function(wrap_pyfunction!(read_cutouts, module)?)?;
    module.add_function(wrap_pyfunction!(read_images, module)?)?;
    module.add_function(wrap_pyfunction!(read_hdus, module)?)?;
    module.add_function(wrap_pyfunction!(read_images_and_headers, module)?)
}

thread_local! {
    static LIBRARY: Cell<Library> = const { Cell::new(Library::PyTorch) };
}

/// Give the results of this thread to `torch`, `jax`, `numpy`, or with None to nobody. Returns what it was before.
#[pyfunction]
fn set_library(library: Library) -> Option<&'static str> {
    LIBRARY.replace(library).name()
}

/// Numbers for the library that this thread has chosen.
pub fn give(py: Python<'_>, array: Array) -> PyResult<Bound<'_, PyAny>> {
    array.into_python(py, LIBRARY.get())
}

type Objects<'py> = Vec<Bound<'py, PyAny>>;

fn give_all(py: Python<'_>, arrays: Vec<Array>) -> PyResult<Objects<'_>> {
    arrays.into_iter().map(|array| give(py, array)).collect()
}

/// All pixels of an image. With `raw`, these are the numbers in the file, without BSCALE and BZERO.
#[pyfunction]
#[pyo3(signature = (filename, hdu, *, raw=false))]
fn read_image<'py>(py: Python<'py>, filename: &str, hdu: Which, raw: bool) -> PyResult<Bound<'py, PyAny>> {
    let array = away(py, || {
        images::read_whole(&*Fits::open_image_of(filename, &hdu)?, raw, pool::available())
    })?;
    give(py, array)
}

/// The same, or None if there is no image to read, whatever the reason. With None or "auto" for `hdu`, it is the HDU
/// that `first_with_data` finds. Only the path of a file on disk will do for `filename`.
#[pyfunction]
#[pyo3(signature = (filename, hdu, *, raw=false))]
fn read_if_image<'py>(
    filename: &Bound<'py, PyAny>,
    hdu: &Bound<'py, PyAny>,
    raw: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(name) = filename.cast_exact::<PyString>().map(|name| name.to_str()) else {
        return Ok(None);
    };
    let name = name?;
    let which = if hdu.is_none() {
        None
    } else if hdu.is_exact_instance_of::<PyInt>() || hdu.is_exact_instance_of::<PyString>() {
        match hdu.extract() {
            Ok(Which::Name(name)) if name.trim().eq_ignore_ascii_case("auto") => None,
            Ok(which) => Some(which),
            Err(_) => return Ok(None),
        }
    } else {
        return Ok(None);
    };
    let py = filename.py();
    let array = py.detach(|| images::read_if_there(name, which, raw));
    array.map(|array| give(py, array)).transpose()
}

/// The pixels from (x1, y1) to (x2, y2), without the last row and column, or as many of them as the image has.
#[pyfunction]
fn read_window<'py>(
    py: Python<'py>,
    filename: &str,
    hdu: Which,
    x1: i64,
    y1: i64,
    x2: i64,
    y2: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let array = away(py, || {
        images::read_window(&*images::open_with_two_axes(filename, &hdu)?, [x1, y1, x2, y2])
    })?;
    give(py, array)
}

/// The first column and row of each cutout.
enum Corners {
    Tensor(View),
    List(Vec<[i64; 2]>),
}

impl Corners {
    /// They are a tensor (n, 2), or a list of tuples of two integers. To make a tensor of a short list takes longer than
    /// to read a small cutout.
    fn of(object: &Bound<'_, PyAny>) -> PyResult<Corners> {
        let list = object.cast_exact::<PyList>().ok().and_then(|list| {
            let corner = |corner: Bound<'_, PyAny>| {
                let corner = corner.cast_exact::<PyTuple>().ok()?;
                let number = |place: usize| {
                    let number = corner.get_borrowed_item(place).ok()?;
                    number.cast_exact::<PyInt>().ok()?.extract::<i64>().ok()
                };
                (corner.len() == 2).then(|| Some([number(0)?, number(1)?])).flatten()
            };
            list.iter().map(corner).collect::<Option<Vec<_>>>()
        });
        list.map_or_else(|| View::of(object).map(Corners::Tensor), |list| Ok(Corners::List(list)))
    }

    /// Column and row, one corner after the other.
    fn numbers(&self) -> bolide_base::Result<&[i64]> {
        match self {
            Corners::Tensor(tensor) => match *tensor.shape() {
                [_, 2] => tensor.numbers(),
                _ => Err(Error::Argument(format!(
                    "corners have the shape {:?}, and not (n, 2)",
                    tensor.shape()
                ))),
            },
            Corners::List(corners) => Ok(corners.as_flattened()),
        }
    }
}

/// What a caller wants to have cut out. See [`Corners`].
struct Request<'a, 'py> {
    corners: &'a Bound<'py, PyAny>,
    width: i64,
    height: i64,
    out: Option<&'a Bound<'py, PyAny>>,
    threads: usize,
}

impl<'py> Request<'_, 'py> {
    /// Fills `out` and returns None, or returns a new tensor (n, ..., height, width), also when `out` has a type that
    /// the pixels have to be cast to.
    fn read(
        self,
        open: impl FnOnce() -> bolide_base::Result<std::sync::Arc<bolide::Image>> + Send,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = self.corners.py();
        let corners = Corners::of(self.corners)?;
        let mut out = self.out.map(View::of).transpose()?;
        let (width, height) = (self.width, self.height);
        let threads = if self.threads > 0 {
            self.threads
        } else {
            pool::available()
        };
        let array = away(py, || {
            let corners = corners.numbers()?;
            let cutouts = Cutouts::new(open()?, corners, width, height)?;
            let Some(out) = &mut out else {
                return cutouts.read(threads).map(Some);
            };
            if out.shape() != cutouts.shape {
                return Err(Error::Argument(format!(
                    "out has the shape {}, but the cutouts have {}",
                    text(out.shape()),
                    text(&cutouts.shape)
                )));
            }
            match cutouts.type_for(out.dtype()) {
                Some(to) => cutouts.read_into(to, out.bytes_mut()?, threads).map(|()| None),
                None => cutouts.read(threads).map(Some),
            }
        })?;
        array.map(|array| give(py, array)).transpose()
    }
}

/// A shape as Python writes it.
fn text(shape: &[usize]) -> String {
    let sides: Vec<_> = shape.iter().map(ToString::to_string).collect();
    format!("({})", sides.join(", "))
}

/// Cutouts of one size from an image. See `Request`.
#[pyfunction]
#[pyo3(signature = (filename, hdu, corners, width, height, out=None, threads=0))]
fn read_cutouts<'py>(
    filename: &str,
    hdu: Which,
    corners: &Bound<'py, PyAny>,
    width: i64,
    height: i64,
    out: Option<&Bound<'py, PyAny>>,
    threads: usize,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let request = Request {
        corners,
        width,
        height,
        out,
        threads,
    };
    request.read(|| images::open_with_two_axes(filename, &hdu))
}

/// The images in the same HDU of many files.
#[pyfunction]
fn read_images(py: Python<'_>, paths: Vec<String>, hdu: i64) -> PyResult<Vec<Bound<'_, PyAny>>> {
    let arrays = away(py, || images::read_files(&paths, hdu))?;
    give_all(py, arrays)
}

/// The images in some HDUs of one version of a file.
#[pyfunction]
fn read_hdus<'py>(py: Python<'py>, path: &str, hdus: Vec<Which>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let arrays = away(py, || images::read_hdus(&Fits::open(path)?, path, &hdus, false))?;
    give_all(py, arrays)
}

/// The same with the headers of these HDUs, as objects of `header`.
#[pyfunction]
#[pyo3(signature = (path, hdus, header, card, *, raw=false))]
fn read_images_and_headers<'py>(
    py: Python<'py>,
    path: &str,
    hdus: Vec<Which>,
    header: &Bound<'py, PyType>,
    card: &Bound<'py, PyType>,
    raw: bool,
) -> PyResult<(Objects<'py>, Objects<'py>)> {
    let (fits, arrays, hdus) = away(py, || {
        let fits = Fits::open(path)?;
        let arrays = images::read_hdus(&fits, path, &hdus, raw)?;
        let hdus = hdus.iter().map(|hdu| fits.hdu(fits.number(hdu)?, "read_header"));
        let hdus = hdus.collect::<bolide_base::Result<Vec<_>>>()?;
        Ok((fits, arrays, hdus))
    })?;
    let headers = Headers::new(header, card)?;
    let headers = hdus.iter().map(|hdu| headers.of(&fits, hdu));
    Ok((give_all(py, arrays)?, headers.collect::<PyResult<_>>()?))
}

/// An image for somebody who reads many parts of it. If another program writes to the file, the next call sees that.
///
/// With `shares`, it uses what other readers have found out about the file, and they use what this one does.
#[pyclass(frozen, module = "bolide")]
struct ImageReader {
    held: Held,
    path: String,
    #[pyo3(get)]
    hdu: i64,
    #[pyo3(get)]
    width: usize,
    #[pyo3(get)]
    height: usize,
}

impl ImageReader {
    fn image(&self) -> bolide_base::Result<std::sync::Arc<bolide::Image>> {
        let changed = |error: Error| {
            let what = "was truncated or changed after it was opened";
            Error::File(format!("SubsetReader: {} {what}: {error}", self.path))
        };
        let fits = self.held.now().map_err(changed)?;
        let fits = fits.ok_or_else(|| Error::File("SubsetReader is closed".into()))?;
        fits.image(self.hdu).map_err(changed)
    }
}

#[pymethods]
impl ImageReader {
    #[new]
    #[pyo3(signature = (filename, hdu=Which::Number(0), shares=false))]
    fn new(py: Python<'_>, filename: &str, hdu: Which, shares: bool) -> PyResult<ImageReader> {
        away(py, || {
            let mut fits = Fits::open(filename)?;
            let hdu = fits.number(&hdu)?;
            if !shares {
                fits = fits.for_many_parts();
            }
            let image = fits.image(hdu)?;
            let axes = images::check_axes(&image)?;
            let shape = &image.layout().grid.shape;
            Ok(ImageReader {
                held: Held::new(fits, filename),
                path: filename.to_owned(),
                hdu,
                width: shape[axes - 1],
                height: shape[axes - 2],
            })
        })
    }

    /// As the function `read_window`.
    fn read<'py>(&self, py: Python<'py>, x1: i64, y1: i64, x2: i64, y2: i64) -> PyResult<Bound<'py, PyAny>> {
        let array = away(py, || images::read_window(&*self.image()?, [x1, y1, x2, y2]))?;
        give(py, array)
    }

    /// As the function `read_cutouts`.
    #[pyo3(signature = (corners, width, height, out=None, threads=0))]
    fn read_cutouts<'py>(
        &self,
        corners: &Bound<'py, PyAny>,
        width: i64,
        height: i64,
        out: Option<&Bound<'py, PyAny>>,
        threads: usize,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let request = Request {
            corners,
            width,
            height,
            out,
            threads,
        };
        request.read(|| self.image())
    }

    fn close(&self) {
        self.held.close();
    }
}
