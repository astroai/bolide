//! A module for Python that reads netCDF classic files (CDF-1, CDF-2 and CDF-5), of which climate models and weather
//! services have many. It gives whole variables, or boxes of them, as the numbers that are in the file: it leaves
//! `scale_factor`, `add_offset` and `_FillValue` to whoever asks.

mod header;

use std::hash::Hash;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::files::Fact;
use bolide_base::lock::Once;
use bolide_base::python::Library;
use bolide_base::slow::Timed;
use bolide_base::steady::steady;
use bolide_base::{Array, Error, Result, files, pool, stores};
use bolide_far::FarFile;
use bolide_far::python::{Given, away};
use bolide_gather::{Block, Disk, Encoding, Gather, Goal, Origin, each_part, swap};
use header::{Attribute, Header, Variable, header_of};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// A thread reads about so many bytes at a time.
const PART: usize = 1 << 20;
/// To find a run of values takes about as long as to copy so many bytes.
const RUN: usize = 256;

/// A file with its header.
struct Open {
    origin: Arc<dyn Origin>,
    header: Arc<Header>,
}

impl Open {
    fn new(origin: impl Origin + 'static) -> Result<Open> {
        let header = Arc::new(header_of(&origin)?);
        let origin = Arc::new(origin);
        Ok(Open { origin, header })
    }
}

/// What is known about a file on a disk for as long as it does not change.
#[derive(Default)]
struct Facts(Once<Arc<Header>>);

impl Fact for Facts {
    fn memory(&self) -> usize {
        self.0.get().map_or(0, |header| 4 * header.size)
    }
}

/// Where the bytes come from.
enum Place {
    /// Each request looks at the file that is there now.
    Path(PathBuf),
    /// Bytes in memory, or a file on a server, which stay as they are.
    Kept(Open, String),
}

impl Place {
    fn of(given: Given) -> Result<Place> {
        Ok(match given {
            Given::Path(path) => Place::Path(path),
            Given::Bytes(bytes) => Place::Kept(Open::new(Bytes(bytes))?, "bytes".into()),
            Given::Store(store, name) => {
                // `Timed` finds out how long its answers take, so that whoever needs many of them asks for all at once.
                let open = FarFile::open(store).and_then(|file| Open::new(Timed(file)));
                Place::Kept(open.map_err(|error| error.at(&name))?, name)
            }
        })
    }

    /// Make something of the file, and again if another program writes to it meanwhile.
    fn with<T: Hash>(&self, work: impl Fn(&Open) -> Result<T>) -> Result<T> {
        let path = match self {
            Place::Path(path) => path,
            Place::Kept(open, name) => return work(open).map_err(|error| error.at(name)),
        };
        let made = steady(|| {
            // If somebody has read this file before, it is still open, and its header is known.
            let file = files::open(path)?;
            let known = file.known::<Facts>();
            let origin: Arc<dyn Origin> = Arc::new(Disk::from(file.clone()));
            let header = known.0.get_or_try_init(|| header_of(&*origin).map(Arc::new));
            let made = header.and_then(|header| {
                let header = header.clone();
                work(&Open { origin, header })
            });
            // This comes last, and also after an error, because half of a new file looks like a damaged one.
            file.check()?;
            made
        });
        made.map_err(|error| match error {
            Error::Missing(_) | Error::Forbidden(_) | Error::Argument(_) => error,
            error => error.at(path.display()),
        })
    }
}

/// A part of a variable: along each axis the first index, how many, and how far apart.
#[derive(Clone)]
struct Part {
    start: Vec<u64>,
    count: Vec<usize>,
    step: Vec<u64>,
}

impl Part {
    /// What somebody asks for, or an error if the variable does not have it.
    fn of(variable: &Variable, request: &Request) -> Result<Part> {
        let shape = &variable.shape;
        let rank = shape.len();
        let start = request.start.clone().unwrap_or(vec![0; rank]);
        let step = request.step.clone().unwrap_or(vec![1; rank]);
        let lens = [start.len(), step.len(), request.count.as_ref().map_or(rank, Vec::len)];
        if lens != [rank; 3] || step.contains(&0) {
            return Err(Error::Argument(format!(
                "{} has {rank} axes, and start, count and step need a number for each, and no step is 0",
                variable.name
            )));
        }
        let mut count = Vec::new();
        for axis in 0..rank {
            // As many as there are from the start on, unless somebody says how many.
            let most = shape[axis].saturating_sub(start[axis]).div_ceil(step[axis]);
            let wanted = request.count.as_ref().map_or(most, |count| count[axis]);
            if wanted > most || start[axis] > shape[axis] {
                return Err(Error::Argument(format!(
                    "axis {axis} of {} has {} values, and not {wanted} from {} on in steps of {}",
                    variable.name, shape[axis], start[axis], step[axis]
                )));
            }
            count.push(usize::try_from(wanted).map_err(|_| Error::Memory("this is too large".into()))?);
        }
        Ok(Part { start, count, step })
    }

    fn len(&self) -> usize {
        self.count.iter().product()
    }

    /// Smaller parts in the same order, for the threads.
    fn split(self, size: usize, parts: &mut Vec<Part>) {
        let runs: usize = self.count.split_last().map_or(1, |(_, others)| others.iter().product());
        let axis = self.count.iter().position(|count| *count > 1);
        let (Some(axis), true) = (axis, self.len() * size + runs * RUN > PART) else {
            return parts.push(self);
        };
        let half = self.count[axis] / 2;
        let (mut first, mut second) = (self.clone(), self);
        first.count[axis] = half;
        second.count[axis] -= half;
        second.start[axis] += half as u64 * second.step[axis];
        first.split(size, parts);
        second.split(size, parts);
    }
}

/// The bytes from one index of each axis to the next one, if every value of the part is in a file of this size.
fn strides(variable: &Variable, part: &Part, file_size: u64) -> Option<Vec<u64>> {
    let size = variable.dtype.size() as u64;
    let mut strides = vec![size; part.start.len()];
    for axis in (1..strides.len()).rev() {
        strides[axis - 1] = strides[axis].checked_mul(variable.shape[axis])?;
    }
    if let Some(record) = variable.record {
        strides[0] = record;
    }
    let mut end = variable.begin.checked_add(size)?;
    for (axis, stride) in strides.iter().enumerate() {
        let last = part.start[axis] + (part.count[axis] as u64 - 1) * part.step[axis];
        end = end.checked_add(last.checked_mul(*stride)?)?;
    }
    (end <= file_size).then_some(strides)
}

/// Read a part, ask for it, or make a plan for it. `strides` are in bytes.
fn gather(origin: &Arc<dyn Origin>, variable: &Variable, strides: &[u64], part: &Part, goal: Goal) -> Result<()> {
    let size = variable.dtype.size();
    let swapped = (size > 1 && cfg!(target_endian = "little")).then_some(size);
    let mut gather = Gather::new(origin, Encoding::Plain { size, swapped }, goal);
    let first: u64 = part
        .start
        .iter()
        .zip(strides)
        .map(|(start, stride)| start * stride)
        .sum();
    // One value, and then the same again for each index of the last axis, of the one before, and so on.
    let mut block = Block::run(variable.begin + first, 0, 0, 1);
    let mut len = 1;
    for (axis, &count) in part.count.iter().enumerate().rev() {
        let stride = strides[axis] * part.step[axis];
        if !stride.is_multiple_of(size as u64) {
            // Places are counted in values, and a record can have an odd number of bytes. So each is a block, and that
            // can only be so along the first axis.
            for i in 0..count {
                let mut record = block.clone();
                record.base += i as u64 * stride;
                record.to = i * len;
                gather.add(record)?;
            }
            return gather.finish();
        }
        block.repeat(count, stride / size as u64, len);
        len *= count;
    }
    gather.add(block)?;
    gather.finish()
}

struct Request {
    name: String,
    start: Option<Vec<u64>>,
    count: Option<Vec<u64>>,
    step: Option<Vec<u64>>,
}

fn numbers_of(open: &Open, request: &Request) -> Result<Array> {
    let Open { origin, header } = open;
    let variable = header.variables.iter().find(|variable| variable.name == request.name);
    let variable = variable.ok_or_else(|| Error::Argument(format!("there is no variable {}", request.name)))?;
    let part = Part::of(variable, request)?;
    let size = variable.dtype.size();
    if part.count.contains(&0) {
        return Array::new(variable.dtype, &part.count);
    }
    // The values of a part are at different places of the file, so whatever is in it, the array is not larger.
    let strides = strides(variable, &part, origin.size());
    let strides =
        strides.ok_or_else(|| Error::File(format!("the file is damaged: it ends within {}", variable.name)))?;
    let mut array = Array::for_bytes_at(variable.begin, variable.dtype, &part.count)?;
    let mut parts = Vec::new();
    part.split(size, &mut parts);
    let mut rest = array.bytes_mut();
    // Whether the numbers should go past the caches of the processor, which are too small for a long array.
    let is_past = stores::pays(rest);
    let mut jobs = Vec::with_capacity(parts.len());
    for part in &parts {
        let (out, others) = rest.split_at_mut(part.len() * size);
        jobs.push((part, out));
        rest = others;
    }
    // Several threads read. Where every answer takes long, they ask for the next parts before they need them.
    let ask = |i: usize| _ = gather(origin, variable, &strides, &parts[i], Goal::Ask);
    each_part(jobs, PART, pool::available(), ask, |(part, out)| {
        let goal = if is_past { Goal::Past(out) } else { Goal::Read(out) };
        gather(origin, variable, &strides, part, goal)
    })?;
    Ok(array)
}

/// A netCDF classic file.
#[pyclass(frozen)]
struct File(Place);

/// Names and values: a `str` for text, and arrays of NumPy for numbers.
fn attributes_of<'py>(py: Python<'py>, attributes: &[Attribute]) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for one in attributes {
        if one.is_text {
            dict.set_item(&one.name, String::from_utf8_lossy(&one.bytes))?;
            continue;
        }
        let size = one.dtype.size();
        let mut array = Array::new(one.dtype, &[one.bytes.len() / size])?;
        array.bytes_mut().copy_from_slice(&one.bytes);
        if cfg!(target_endian = "little") {
            swap(array.bytes_mut(), Some(size));
        }
        dict.set_item(&one.name, array.into_python(py, Library::NumPy)?)?;
    }
    Ok(dict)
}

impl File {
    fn header(&self, py: Python<'_>) -> PyResult<Arc<Header>> {
        away(py, || self.0.with(|open| Ok(open.header.clone())))
    }
}

#[pymethods]
impl File {
    /// The dimensions and their sizes.
    #[getter]
    fn dimensions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for one in &self.header(py)?.dimensions {
            dict.set_item(&one.name, one.size)?;
        }
        Ok(dict)
    }

    /// The attributes of the file.
    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        attributes_of(py, &self.header(py)?.attributes)
    }

    /// For each variable a dict with its `dtype`, `dimensions`, `shape`, `attributes`, and whether it `has_records`.
    #[getter]
    fn variables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (header, dict) = (self.header(py)?, PyDict::new(py));
        for one in &header.variables {
            let about = PyDict::new(py);
            about.set_item("dtype", one.dtype.name())?;
            let names = one.dimensions.iter().map(|id| &header.dimensions[*id].name);
            about.set_item("dimensions", PyTuple::new(py, names.collect::<Vec<_>>())?)?;
            about.set_item("shape", PyTuple::new(py, &one.shape)?)?;
            about.set_item("attributes", attributes_of(py, &one.attributes)?)?;
            about.set_item("has_records", one.record.is_some())?;
            dict.set_item(&one.name, about)?;
        }
        Ok(dict)
    }

    /// The values of a variable, or of a box of it: `count` of them from `start` on along each axis, `step` apart.
    /// `library` is "numpy", "torch" or "jax".
    #[pyo3(signature = (name, start=None, count=None, step=None, library=Library::NumPy))]
    fn read(
        &self,
        py: Python<'_>,
        name: String,
        start: Option<Vec<u64>>,
        count: Option<Vec<u64>>,
        step: Option<Vec<u64>>,
        library: Library,
    ) -> PyResult<Py<PyAny>> {
        let request = Request {
            name,
            start,
            count,
            step,
        };
        // Other threads of Python run meanwhile, and Ctrl-C ends the wait for a server.
        let array = away(py, || self.0.with(|open| numbers_of(open, &request)))?;
        Ok(array.into_python(py, library)?.unbind())
    }
}

/// Open a path, an address such as `https://…` or `s3://…`, a file that is open in Python, or bytes.
#[pyfunction]
fn open(source: &Bound<'_, PyAny>) -> PyResult<File> {
    let given = Given::of(source)?;
    away(source.py(), || {
        let place = Place::of(given)?;
        place.with(|_| Ok(()))?; // so that a file that is no netCDF file is an error here
        Ok(File(place))
    })
}

/// The functions for tensors rely on `gil_used`.
#[pymodule(gil_used = true)]
fn netcdf_reader(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<File>()?;
    module.add_function(wrap_pyfunction!(open, module)?)
}
