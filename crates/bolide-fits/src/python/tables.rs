//! Tables as tensors, or as columns for Arrow.

use bolide_base::arrow::Column;
use bolide_base::python::{View, arrow::capsules};
use bolide_base::{Array, DType, Error, pool};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyFloat, PyInt, PyString, PyTuple};

use super::images::give;
use super::{VersionTuple, away, raised, version_tuple};
use crate::tables::arrow::{self, Wishes};
use crate::tables::{self, Choice, Literal, Op, Plan, Reader, Terms, Test, Values};
use crate::{Fits, Held, Which};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Table>()?;
    module.add_class::<Batch>()
}

/// A table that stays open, whatever the name of its file leads to later. If another program writes to the file, the
/// next call sees that.
///
/// All methods take the same arguments for the rows. `start` and `stop` count from 0. `rows` has the numbers of any
/// rows in any order, in place of a window. `where` is a test as `torchfits.where.parse_where_expression` returns it,
/// and leaves those rows of the others for which it holds.
#[pyclass(frozen, module = "bolide")]
struct Table {
    held: Held,
    #[pyo3(get)]
    hdu: i64,
}

/// Which rows somebody wants.
struct Request<'a> {
    start: usize,
    stop: Option<usize>,
    rows: Option<Vec<usize>>,
    test: Option<Test>,
    columns: Option<&'a [String]>,
    terms: Terms,
}

impl<'a> Request<'a> {
    fn new(
        columns: &'a Option<Vec<String>>,
        start: usize,
        stop: Option<usize>,
        rows: Option<&Bound<'_, PyAny>>,
        test: Option<&Bound<'_, PyTuple>>,
        terms: Terms,
    ) -> PyResult<Request<'a>> {
        if rows.is_some() && (start, stop) != (0, None) {
            return Err(PyValueError::new_err("rows cannot be combined with a window"));
        }
        Ok(Request {
            start,
            stop,
            rows: rows.map(numbers).transpose()?,
            test: test.map(read_test).transpose()?,
            columns: columns.as_deref(),
            terms,
        })
    }

    /// Give `work` the rows of a table that this asks for.
    fn with<T>(
        &self,
        reader: &Reader<'_>,
        work: impl FnOnce(Choice<'_>) -> bolide_base::Result<T>,
    ) -> bolide_base::Result<T> {
        let choice = match &self.rows {
            Some(rows) => Choice::List(rows),
            None => {
                let all = reader.table.rows;
                Choice::Span(self.start.min(all), self.stop.unwrap_or(all).min(all))
            }
        };
        match &self.test {
            Some(test) => {
                let plan = Plan::new(reader.table, test, self.terms)?;
                work(Choice::List(&reader.matches(choice, &plan)?))
            }
            None => work(choice),
        }
    }
}

/// Row numbers from a list, or from a tensor or an array of any library.
fn numbers(object: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let wrong = |row: i64| PyValueError::new_err(format!("there is no row {row}"));
    let check = |row: i64| usize::try_from(row).map_err(|_| wrong(row));
    if let Ok(rows) = object.extract::<Vec<i64>>() {
        return rows.into_iter().map(check).collect();
    }
    let view = View::of(object)?;
    if view.dtype() != DType::Int64 || view.shape().len() != 1 {
        return Err(PyTypeError::new_err("rows have to be int64 numbers with one axis"));
    }
    let mut rows = Array::new(DType::Int64, view.shape()).map_err(raised)?;
    view.copy_to(rows.bytes_mut());
    rows.numbers::<i64>().iter().map(|&row| check(row)).collect()
}

/// A test from tuples such as `("cmp", "MAG", "<", 20)`.
fn read_test(tuple: &Bound<'_, PyTuple>) -> PyResult<Test> {
    let kind: String = tuple.get_item(0)?.extract()?;
    let part = |i| -> PyResult<Box<Test>> { Ok(Box::new(read_test(tuple.get_item(i)?.cast()?)?)) };
    let name = || tuple.get_item(1)?.extract::<String>();
    Ok(match &kind[..] {
        "and" => Test::And(part(1)?, part(2)?),
        "or" => Test::Or(part(1)?, part(2)?),
        "not" => Test::Not(part(1)?),
        "cmp" => {
            let op: String = tuple.get_item(2)?.extract()?;
            let op = match &op[..] {
                "==" => Op::Equal,
                "!=" => Op::Different,
                "<" => Op::Less,
                "<=" => Op::LessOrEqual,
                ">" => Op::Greater,
                ">=" => Op::GreaterOrEqual,
                _ => return Err(PyValueError::new_err(format!("Unsupported where operator '{op}'"))),
            };
            Test::Compare(name()?, op, read_literal(&tuple.get_item(3)?)?)
        }
        "in" => {
            let literals = tuple.get_item(2)?;
            let literals = literals.try_iter()?.map(|literal| read_literal(&literal?));
            Test::OneOf(
                name()?,
                literals.collect::<PyResult<_>>()?,
                tuple.get_item(3)?.extract()?,
            )
        }
        "between" => {
            let (low, high) = (read_literal(&tuple.get_item(2)?)?, read_literal(&tuple.get_item(3)?)?);
            Test::Between(name()?, low, high, tuple.get_item(4)?.extract()?)
        }
        "isnull" => Test::IsMissing(name()?, tuple.get_item(2)?.extract()?),
        _ => return Err(PyValueError::new_err("Invalid where AST")),
    })
}

fn read_literal(object: &Bound<'_, PyAny>) -> PyResult<Literal> {
    if object.is_none() {
        return Ok(Literal::Null);
    }
    // A bool is an int in Python.
    if let Ok(value) = object.extract::<bool>() {
        return Ok(Literal::Bool(value));
    }
    if object.is_instance_of::<PyInt>() {
        // Larger numbers are beyond every column.
        let limit = if object.lt(0)? { i128::MIN } else { i128::MAX };
        return Ok(Literal::Integer(object.extract().unwrap_or(limit)));
    }
    if object.is_instance_of::<PyFloat>() {
        return Ok(Literal::Real(object.extract()?));
    }
    match object.cast::<PyString>() {
        Ok(text) => Ok(Literal::Text(text.extract()?)),
        Err(_) => Err(PyTypeError::new_err(format!(
            "where compares with numbers and text, and not with {}",
            object.repr()?
        ))),
    }
}

impl Table {
    /// Do something with the table as it is now, without Python.
    fn with<T: Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&Fits, &tables::Table) -> bolide_base::Result<T> + Send,
    ) -> PyResult<T> {
        away(py, || {
            let fits = self.held.now()?;
            let fits = fits.ok_or_else(|| Error::File("the table is closed".into()))?;
            let table = fits.table(self.hdu)?;
            work(&fits, &table)
        })
    }
}

#[pymethods]
impl Table {
    #[new]
    #[pyo3(signature = (path, hdu=Which::Number(1)))]
    fn new(py: Python<'_>, path: &str, hdu: Which) -> PyResult<Table> {
        let (fits, hdu) = away(py, || {
            let fits = Fits::open(path)?;
            let hdu = fits.number(&hdu)?;
            fits.table(hdu)?;
            Ok((fits, hdu))
        })?;
        Ok(Table {
            held: Held::new(fits, path),
            hdu,
        })
    }

    #[getter]
    fn num_rows(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |_, table| Ok(table.rows))
    }

    /// Bytes from one row to the next.
    #[getter]
    fn row_bytes(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |_, table| Ok(table.row))
    }

    /// The names of all columns.
    #[getter]
    fn columns(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.with(py, |_, table| {
            Ok(table.columns.iter().map(|column| column.name.clone()).collect())
        })
    }

    /// `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)` of the file, or None if it is in memory.
    #[getter]
    fn version(&self, py: Python<'_>) -> PyResult<Option<VersionTuple>> {
        self.with(py, |fits, _| Ok(version_tuple(fits.version())))
    }

    /// The columns with these names, or all, as a dict. An entry is a tensor, or for a column with arrays of different
    /// lengths a pair of tensors: all values, and where those of each row begin and the last ones end.
    #[pyo3(signature = (columns=None, start=0, stop=None, *, rows=None, r#where=None, nulls=true, strip=true))]
    #[allow(clippy::too_many_arguments)]
    fn read<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
        start: usize,
        stop: Option<usize>,
        rows: Option<&Bound<'py, PyAny>>,
        r#where: Option<&Bound<'py, PyTuple>>,
        nulls: bool,
        strip: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let terms = Terms {
            strips: strip,
            sees_missing: nulls,
        };
        let request = Request::new(&columns, start, stop, rows, r#where, terms)?;
        let found = self.with(py, |fits, table| {
            let wanted = table.find(request.columns)?;
            let reader = fits.reader(table, pool::available());
            let values = request.with(&reader, |choice| reader.read(choice, &wanted))?;
            let names = wanted.iter().map(|&index| table.columns[index].name.clone());
            Ok(names.zip(values).collect::<Vec<_>>())
        })?;
        let out = PyDict::new(py);
        for (name, values) in found {
            match values {
                Values::Same(array) => out.set_item(name, give(py, array)?)?,
                Values::Ragged { values, offsets } => {
                    out.set_item(name, (give(py, values)?, give(py, offsets)?))?;
                }
            }
        }
        Ok(out)
    }

    /// The same for Arrow: an object that `pyarrow.record_batch` takes. With `decode`, text becomes strings, unless it
    /// is no UTF-8. With `nulls`, numbers that stand for missing values become nulls.
    #[pyo3(signature = (
        columns=None, start=0, stop=None, *, rows=None, r#where=None, nulls=true, strip=true, decode=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read_arrow<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
        start: usize,
        stop: Option<usize>,
        rows: Option<&Bound<'py, PyAny>>,
        r#where: Option<&Bound<'py, PyTuple>>,
        nulls: bool,
        strip: bool,
        decode: bool,
    ) -> PyResult<Batch> {
        let terms = Terms {
            strips: strip,
            sees_missing: nulls,
        };
        let request = Request::new(&columns, start, stop, rows, r#where, terms)?;
        let wishes = Wishes {
            decodes: decode,
            strips: strip,
            sees_missing: nulls,
        };
        let batch = self.with(py, |fits, table| {
            let wanted = table.find(request.columns)?;
            let threads = pool::available();
            let reader = fits.reader(table, threads);
            request.with(&reader, |choice| {
                let rows = choice.len();
                let values = reader.read(choice, &wanted)?;
                let columns = wanted.iter().map(|&index| &table.columns[index]).zip(values);
                let columns = columns.map(|(column, values)| arrow::column(column, values, rows, wishes, threads));
                Ok(Column::rows(columns.collect::<bolide_base::Result<_>>()?, rows))
            })
        })?;
        Ok(Batch(std::sync::Mutex::new(Some(batch))))
    }

    /// The numbers of the rows for which `where` holds.
    #[pyo3(signature = (r#where, start=0, stop=None, *, rows=None, nulls=true, strip=true))]
    #[allow(clippy::too_many_arguments)]
    fn find<'py>(
        &self,
        py: Python<'py>,
        r#where: &Bound<'py, PyTuple>,
        start: usize,
        stop: Option<usize>,
        rows: Option<&Bound<'py, PyAny>>,
        nulls: bool,
        strip: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let terms = Terms {
            strips: strip,
            sees_missing: nulls,
        };
        let request = Request::new(&None, start, stop, rows, Some(r#where), terms)?;
        let rows = self.with(py, |fits, table| {
            let reader = fits.reader(table, pool::available());
            request.with(&reader, |choice| {
                let mut rows = Array::new(DType::Int64, &[choice.len()])?;
                for (at, row) in rows.numbers_mut::<i64>().iter_mut().enumerate() {
                    *row = choice.row(at) as i64;
                }
                Ok(rows)
            })
        })?;
        give(py, rows)
    }

    fn close(&self) {
        self.held.close();
    }

    #[getter]
    fn closed(&self) -> bool {
        self.held.is_closed()
    }
}

/// Rows for any library that knows the C data interface of Arrow. It can be taken over once.
#[pyclass(frozen, module = "bolide")]
struct Batch(std::sync::Mutex<Option<Column>>);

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
        let column = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        capsules(
            py,
            column.ok_or_else(|| PyRuntimeError::new_err("somebody has taken these rows already"))?,
        )
    }
}
