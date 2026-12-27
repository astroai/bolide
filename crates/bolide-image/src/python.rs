//! The same for tensors of Python.
//!
//! The functions take what has no gaps in memory, and types that they know. Otherwise the answer is None, and somebody
//! else has to do the work.

use bolide_base::python::{Library, View};
use bolide_base::{Array, DType, Error, Numbers, Result, pool};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::PIECE;
use crate::clip;
use crate::statistics::{self, Number, Partial, Quantile, Real, Summary};
use crate::stretch::{self, Curve, Line};
use crate::windows::{self, Window};

/// Adds the functions for images to a module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(block_sums, module)?)?;
    module.add_function(wrap_pyfunction!(clip_by_deviation, module)?)?;
    module.add_function(wrap_pyfunction!(clipped_medians, module)?)?;
    module.add_function(wrap_pyfunction!(count_differences, module)?)?;
    module.add_function(wrap_pyfunction!(extremes, module)?)?;
    module.add_function(wrap_pyfunction!(image_statistics, module)?)?;
    module.add_function(wrap_pyfunction!(kept_or, module)?)?;
    module.add_function(wrap_pyfunction!(median_and_deviation, module)?)?;
    module.add_function(wrap_pyfunction!(picked, module)?)?;
    module.add_function(wrap_pyfunction!(quantile_neighbours, module)?)?;
    module.add_function(wrap_pyfunction!(scaled, module)?)?;
    module.add_function(wrap_pyfunction!(stretched, module)?)?;
    module.add_function(wrap_pyfunction!(windows_of, module)?)
}

/// A tensor of `float32` after a [`Curve`]: `arcsinh`, `log` or `root`. The numbers for the curve are those that it has.
/// What is not finite or not to `keep` becomes NaN.
#[pyfunction]
#[pyo3(signature = (tensor, curve, factor=1.0, norm=1.0, least=0.0, *, keep=None))]
fn stretched<'py>(
    tensor: &Bound<'py, PyAny>,
    curve: &str,
    factor: f64,
    norm: f64,
    least: f64,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let curve = match curve {
        "arcsinh" => Curve::Arcsinh { factor, norm },
        "log" => Curve::Log { factor, least, norm },
        "root" => Curve::Root,
        other => return Err(Error::Argument(format!("there is no curve {other:?}")).into()),
    };
    let some = with_some(tensor, keep)?;
    let Some((view, keep)) = some.filter(|(view, _)| view.dtype() == DType::Float32) else {
        return Ok(None);
    };
    let out = tensor.py().detach(|| {
        let mut out = Array::new(DType::Float32, view.shape())?;
        let keep = keep.as_ref().map(View::bytes).transpose()?;
        stretch::stretch(Partial::new(view.numbers()?, keep), out.numbers_mut(), curve);
        Ok::<_, Error>(out)
    })?;
    out.into_python(tensor.py(), Library::PyTorch).map(Some)
}

/// `(tensor - offset) / scale`, after the numbers are brought between `least` and `most` (see [`stretch::Line`]). What is
/// not finite or not to `keep` becomes NaN. Each of the four is a tensor that [`is_for_parts`].
#[pyfunction]
#[pyo3(signature = (tensor, *, offset=None, scale=None, least=None, most=None, keep=None))]
fn scaled<'py>(
    tensor: &Bound<'py, PyAny>,
    offset: Option<&Bound<'py, PyAny>>,
    scale: Option<&Bound<'py, PyAny>>,
    least: Option<&Bound<'py, PyAny>>,
    most: Option<&Bound<'py, PyAny>>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_parts<T: Real>(view: &View, keep: Option<&View>, line: &[Option<View>; 4]) -> Result<Array> {
        let mut out = Array::new(T::DTYPE, view.shape())?;
        let keep = keep.map(View::bytes).transpose()?;
        let mut values = Vec::new();
        for (value, nothing) in line.iter().zip([f64::NEG_INFINITY, f64::INFINITY, 0.0, 1.0]) {
            let some = value.as_ref().map(View::numbers::<T>).transpose()?;
            values.push(some.map_or_else(|| vec![T::of(nothing)], <[T]>::to_vec));
        }
        let count = values.iter().map(Vec::len).max().unwrap_or(1);
        let size = view.count() / count.max(1);
        if size > 0 {
            let line = |part: usize| {
                let [least, most, offset, scale] = [0, 1, 2, 3].map(|n| {
                    let values: &[T] = &values[n];
                    *values.get(part).unwrap_or(&values[0])
                });
                Line {
                    limits: [least, most],
                    offset,
                    scale,
                }
            };
            let parts = out.numbers_mut::<T>().chunks_exact_mut(size);
            let parts = parts.zip(view.numbers::<T>()?.chunks_exact(size)).enumerate();
            pool::run_each(parts.collect(), threads_for(count), |(i, (out, part))| {
                let part = Partial::new(part, keep.map(|keep| &keep[i * size..][..size]));
                stretch::scale(part, out, line(i));
                Ok::<_, Error>(())
            })?;
        }
        Ok(out)
    }
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let mut line = [None, None, None, None];
    for (value, given) in line.iter_mut().zip([least, most, offset, scale]) {
        *value = given.map(View::of).transpose()?;
    }
    let counts = line.iter().flatten().map(Numbers::count).filter(|&count| count != 1);
    let are_as_many = counts.clone().all(|count| Some(count) == counts.clone().next());
    if !are_as_many || !line.iter().flatten().all(|value| is_for_parts(&view, value)) {
        return Ok(None);
    }
    let out = tensor.py().detach(|| match view.dtype() {
        DType::Float32 => of_parts::<f32>(&view, keep.as_ref(), &line).map(Some),
        DType::Float64 => of_parts::<f64>(&view, keep.as_ref(), &line).map(Some),
        _ => Ok(None),
    })?;
    out.map(|out| out.into_python(tensor.py(), Library::PyTorch))
        .transpose()
}

/// Whether these are numbers for a tensor, one for all of it or one for each part: they have the type and as many axes,
/// the first ones of them are as long as those of the tensor, and the others are 1.
fn is_for_parts(view: &View, values: &View) -> bool {
    let (all, shape) = (view.shape(), values.shape());
    let same = all.iter().zip(shape).take_while(|(a, b)| a == b).count();
    let fits = values.count() == 1 || all.len() == shape.len() && shape[same..].iter().all(|&n| n == 1);
    fits && !values.is_swapped() && values.is_contiguous() && values.dtype() == view.dtype()
}

/// The numbers of a tensor and the truth values that say which of them are to keep, if we can work with both.
fn with_keep(tensor: &Bound<'_, PyAny>, keep: &Bound<'_, PyAny>) -> PyResult<Option<(View, View)>> {
    let (view, keep) = (View::of(tensor)?, View::of(keep)?);
    if view.is_swapped() || !view.is_contiguous() || !keep.is_contiguous() {
        return Ok(None);
    }
    if keep.dtype() != DType::Bool || keep.shape() != view.shape() {
        return Err(Error::Argument("keep has to give one truth value for each number".into()).into());
    }
    Ok(Some((view, keep)))
}

/// One row can have more than one thread by itself. Otherwise each thread takes a row.
fn threads_for(rows: usize) -> usize {
    if rows == 1 { 1 } else { usize::MAX }
}

/// Take out outliers of each row, which is the last axis (see [`clip::by_deviation`]). Afterwards `keep` says what is
/// left. The answer has the mean of that, in the type of the tensor, one number in each row.
#[pyfunction]
fn clip_by_deviation<'py>(
    tensor: &Bound<'py, PyAny>,
    keep: &Bound<'py, PyAny>,
    limit: f64,
    passes: usize,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_rows<T: Real>(view: &View, keep: &mut View, limit: f64, passes: usize) -> Result<Array> {
        let mut shape = view.shape().to_vec();
        let width = shape.last_mut().map_or(1, |last| std::mem::replace(last, 1));
        let mut means = vec![T::of(0.0); shape.iter().product()];
        if width > 0 {
            let rows = view.numbers::<T>()?.chunks_exact(width);
            let rows = rows.zip(keep.bytes_mut()?.chunks_exact_mut(width));
            let threads = threads_for(means.len());
            pool::run_each(means.iter_mut().zip(rows).collect(), threads, |(mean, (row, keep))| {
                *mean = T::of(clip::by_deviation(row, keep, limit, passes));
                Ok::<_, Error>(())
            })?;
        }
        Array::of(&means, &shape)
    }
    let Some((view, mut keep)) = with_keep(tensor, keep)? else {
        return Ok(None);
    };
    let means = tensor.py().detach(|| match view.dtype() {
        DType::Float32 => of_rows::<f32>(&view, &mut keep, limit, passes).map(Some),
        DType::Float64 => of_rows::<f64>(&view, &mut keep, limit, passes).map(Some),
        _ => Ok(None),
    })?;
    let means = means.map(|means| means.into_python(tensor.py(), Library::PyTorch));
    means.transpose()
}

/// The numbers of a tensor that are to `keep`, and those of `fill` in place of the others (see [`is_for_parts`]).
#[pyfunction]
fn kept_or<'py>(
    tensor: &Bound<'py, PyAny>,
    keep: &Bound<'py, PyAny>,
    fill: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_parts<T: Real>(view: &View, keep: &View, fill: &View) -> Result<Array> {
        let mut out = Array::new(T::DTYPE, view.shape())?;
        let fill = fill.numbers::<T>()?;
        let size = view.count() / fill.len().max(1);
        if size > 0 {
            let parts = view
                .numbers::<T>()?
                .chunks_exact(size)
                .zip(keep.bytes()?.chunks_exact(size));
            let parts = out.numbers_mut::<T>().chunks_exact_mut(size).zip(parts).zip(fill);
            pool::run_each(
                parts.collect(),
                threads_for(fill.len()),
                |((out, (part, keep)), fill)| {
                    clip::or_else(part, keep, *fill, out);
                    Ok::<_, Error>(())
                },
            )?;
        }
        Ok(out)
    }
    let Some((view, keep)) = with_keep(tensor, keep)? else {
        return Ok(None);
    };
    let fill = View::of(fill)?;
    if !is_for_parts(&view, &fill) {
        return Ok(None);
    }
    let out = tensor.py().detach(|| match view.dtype() {
        DType::Float32 => of_parts::<f32>(&view, &keep, &fill).map(Some),
        DType::Float64 => of_parts::<f64>(&view, &keep, &fill).map(Some),
        _ => Ok(None),
    })?;
    out.map(|out| out.into_python(tensor.py(), Library::PyTorch))
        .transpose()
}

/// The numbers of a tensor, and which of them are to `keep`, if we can work with both.
fn with_some(tensor: &Bound<'_, PyAny>, keep: Option<&Bound<'_, PyAny>>) -> PyResult<Option<(View, Option<View>)>> {
    if let Some(keep) = keep {
        return Ok(with_keep(tensor, keep)?.map(|(view, keep)| (view, Some(keep))));
    }
    let view = View::of(tensor)?;
    Ok((!view.is_swapped() && view.is_contiguous()).then_some((view, None)))
}

/// What `of_row` says about each row, which is the last axis: `N` numbers in the type of the tensor, or `N` for each of
/// so many `parts`. The answers are `N` tensors with one number in each row, and one more axis in front for the parts.
fn of_rows<T: Real, const N: usize>(
    view: &View,
    keep: Option<&View>,
    parts: Option<usize>,
    of_row: impl Fn(Partial<'_, T>) -> Vec<[T; N]> + Sync,
) -> Result<Option<Vec<Array>>> {
    let Some((&width, lead)) = view.shape().split_last().filter(|(width, _)| **width > 0) else {
        return Ok(None);
    };
    let keep = keep.map(View::bytes).transpose()?;
    let rows = view.numbers::<T>()?.chunks_exact(width).enumerate();
    let rows = rows.map(|(i, row)| Partial::new(row, keep.map(|keep| &keep[i * width..][..width])));
    let mut found = vec![Vec::new(); view.count() / width];
    let threads = threads_for(found.len());
    pool::run_each(found.iter_mut().zip(rows).collect(), threads, |(found, row)| {
        *found = of_row(row);
        Ok::<_, Error>(())
    })?;
    let shape: Vec<usize> = parts.iter().chain(lead).chain(&[1]).copied().collect();
    let array = |n: usize| {
        let all = (0..parts.unwrap_or(1)).flat_map(|part| found.iter().map(move |row| row[part][n]));
        Array::of(&all.collect::<Vec<_>>(), &shape)
    };
    (0..N).map(array).collect::<Result<_>>().map(Some)
}

fn into_tuple<'py>(py: Python<'py>, arrays: Option<Vec<Array>>) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let Some(arrays) = arrays else { return Ok(None) };
    let tensors = arrays.into_iter().map(|array| array.into_python(py, Library::PyTorch));
    PyTuple::new(py, tensors.collect::<PyResult<Vec<_>>>()?).map(Some)
}

/// The numbers next to some quantiles of each row, which is the last axis, and how far the quantile is on the way from
/// the lower to the upper one: three tensors of PyTorch, with one more axis in front for the quantiles, and one number in
/// each row. What is not finite or not to `keep` does not count. The rule is that of `torch.nanquantile`, which only has
/// to go this way then.
#[pyfunction]
#[pyo3(signature = (tensor, q, keep=None))]
fn quantile_neighbours<'py>(
    tensor: &Bound<'py, PyAny>,
    q: Vec<f64>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    fn of_type<T: Real>(view: &View, keep: Option<&View>, q: &[f64]) -> Result<Option<Vec<Array>>> {
        of_rows::<T, 3>(view, keep, Some(q.len()), |row| {
            let all = statistics::quantiles(row, q).into_iter();
            all.map(|Quantile { below, above, weight }| [below, above, weight])
                .collect()
        })
    }
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let found = tensor.py().detach(|| match view.dtype() {
        DType::Float32 => of_type::<f32>(&view, keep.as_ref(), &q),
        DType::Float64 => of_type::<f64>(&view, keep.as_ref(), &q),
        _ => Ok(None),
    })?;
    into_tuple(tensor.py(), found)
}

/// The numbers at some places of each row, which is the last axis, and for each row how many of them are there. What is
/// not finite or not to `keep` is NaN. The answer is in `float64` for types that `float32` has no room for by far, and
/// otherwise in `float32`.
#[pyfunction]
#[pyo3(signature = (tensor, places, keep=None))]
fn picked<'py>(
    tensor: &Bound<'py, PyAny>,
    places: &Bound<'py, PyAny>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<(Bound<'py, PyAny>, Vec<usize>)>> {
    fn of_type<T: Number, R: Real>(view: &View, places: &[i64], keep: Option<&View>) -> Result<(Array, Vec<usize>)> {
        let mut shape = view.shape().to_vec();
        let width = shape.last_mut().map_or(1, |last| std::mem::replace(last, places.len()));
        let mut out = Array::new(R::DTYPE, &shape)?;
        let mut counts = Vec::new();
        if width > 0 && !places.is_empty() {
            let keep = keep.map(View::bytes).transpose()?;
            let rows = Partial::new(view.numbers::<T>()?, keep).parts(width);
            for (row, out) in rows.zip(out.numbers_mut::<R>().chunks_exact_mut(places.len())) {
                let count = statistics::pick(row, places, out);
                counts.push(count.ok_or_else(|| Error::Argument("a row has no such place".into()))?);
            }
        }
        Ok((out, counts))
    }
    let places = View::of(places)?;
    let Some((view, keep)) = with_some(tensor, keep)?.filter(|_| places.dtype() == DType::Int64) else {
        return Ok(None);
    };
    macro_rules! of_types {
        ($($dtype:ident = $type:ty as $as:ty),*) => {
            tensor.py().detach(|| match view.dtype() {
                $(DType::$dtype => of_type::<$type, $as>(&view, places.numbers()?, keep.as_ref()).map(Some),)*
                _ => Ok(None),
            })
        };
    }
    let found = of_types!(
        UInt8 = u8 as f32,
        Int8 = i8 as f32,
        UInt16 = u16 as f32,
        Int16 = i16 as f32,
        UInt32 = u32 as f32,
        Int32 = i32 as f32,
        Int64 = i64 as f64,
        Float32 = f32 as f32,
        Float64 = f64 as f64
    )?;
    let Some((values, counts)) = found else { return Ok(None) };
    Ok(Some((values.into_python(tensor.py(), Library::PyTorch)?, counts)))
}

/// The sums of blocks of so many rows and columns in the last two axes, and how many numbers of each block are there.
/// What is not finite or not to `keep` does not count.
#[pyfunction]
#[pyo3(signature = (tensor, block, keep=None))]
fn block_sums<'py>(
    tensor: &Bound<'py, PyAny>,
    block: [usize; 2],
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    fn of_type<T: Real>(view: &View, block: [usize; 2], keep: Option<&View>) -> Result<Vec<Array>> {
        let mut shape = view.shape().to_vec();
        let Some(image) = shape.last_chunk_mut::<2>().filter(|image| {
            let sizes = image.iter().zip(block);
            sizes.into_iter().all(|(&n, block)| block > 0 && n % block == 0)
        }) else {
            return Err(Error::Argument("an image has to be a whole number of blocks".into()));
        };
        let width = image[1];
        *image = [image[0] / block[0], width / block[1]];
        let (mut sums, mut counts) = (Array::new(T::DTYPE, &shape)?, Array::new(T::DTYPE, &shape)?);
        let numbers = Partial::new(view.numbers::<T>()?, keep.map(View::bytes).transpose()?);
        windows::sum_blocks(numbers, width, block, sums.numbers_mut(), counts.numbers_mut());
        Ok(vec![sums, counts])
    }
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let found = tensor.py().detach(|| match view.dtype() {
        DType::Float32 => of_type::<f32>(&view, block, keep.as_ref()).map(Some),
        DType::Float64 => of_type::<f64>(&view, block, keep.as_ref()).map(Some),
        _ => Ok(None),
    })?;
    into_tuple(tensor.py(), found)
}

/// One window of `size` out of each image, as a new tensor. The axes of the tensor are the windows, the planes that share
/// one, rows and columns. A window is `(first, by_row, by_column)` (see [`Window`]), so it can also mirror or turn its
/// image.
#[pyfunction]
fn windows_of<'py>(
    tensor: &Bound<'py, PyAny>,
    windows: Vec<(isize, isize, isize)>,
    size: [usize; 2],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_size<const N: usize>(view: &View, windows: &[Window], size: [usize; 2]) -> Result<Array> {
        let shape = [view.shape()[0], view.shape()[1], size[0], size[1]];
        let mut out = Array::new(view.dtype(), &shape)?;
        let images = view.bytes()?.as_chunks::<N>().0;
        windows::copy(images, windows, shape[1], size, out.bytes_mut().as_chunks_mut::<N>().0)?;
        Ok(out)
    }
    let view = View::of(tensor)?;
    if view.is_swapped() || !view.is_contiguous() {
        return Ok(None);
    }
    if view.shape().len() != 4 || view.shape()[0] != windows.len() {
        return Err(Error::Argument("there has to be one window for each group of images".into()).into());
    }
    let windows = windows.into_iter();
    let windows: Vec<Window> = windows
        .map(|(first, by_row, by_column)| Window {
            first,
            by_row,
            by_column,
        })
        .collect();
    let out = tensor.py().detach(|| match view.dtype().size() {
        1 => of_size::<1>(&view, &windows, size).map(Some),
        2 => of_size::<2>(&view, &windows, size).map(Some),
        4 => of_size::<4>(&view, &windows, size).map(Some),
        8 => of_size::<8>(&view, &windows, size).map(Some),
        _ => Ok(None),
    })?;
    out.map(|out| out.into_python(tensor.py(), Library::PyTorch))
        .transpose()
}

/// The median of each row, which is the last axis, and its deviation (see [`statistics::median_and_deviation`]), one
/// number in each row. What is not finite or not to `keep` does not count.
#[pyfunction]
#[pyo3(signature = (tensor, keep=None))]
fn median_and_deviation<'py>(
    tensor: &Bound<'py, PyAny>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    fn of_type<T: Real>(view: &View, keep: Option<&View>) -> Result<Option<Vec<Array>>> {
        of_rows::<T, 2>(view, keep, None, |row| {
            vec![statistics::median_and_deviation(row, &mut vec![T::of(0.0); row.len()])]
        })
    }
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let found = tensor.py().detach(|| match view.dtype() {
        DType::Float32 => of_type::<f32>(&view, keep.as_ref()),
        DType::Float64 => of_type::<f64>(&view, keep.as_ref()),
        _ => Ok(None),
    })?;
    into_tuple(tensor.py(), found)
}

/// The least and the greatest number of each row, which is the last axis. What is not finite or not to `keep` does not
/// count. For a row without numbers they are infinity and minus infinity.
#[pyfunction]
#[pyo3(signature = (tensor, keep=None))]
fn extremes<'py>(
    tensor: &Bound<'py, PyAny>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    fn of_type<T: Real>(view: &View, keep: Option<&View>) -> Result<Option<Vec<Array>>> {
        of_rows::<T, 2>(view, keep, None, |row| {
            let (_, found) = row.extremes();
            vec![
                found.map_or([T::of(f64::INFINITY), T::of(f64::NEG_INFINITY)], |(min, max)| {
                    [min, max]
                }),
            ]
        })
    }
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let found = tensor.py().detach(|| match view.dtype() {
        DType::Float32 => of_type::<f32>(&view, keep.as_ref()),
        DType::Float64 => of_type::<f64>(&view, keep.as_ref()),
        _ => Ok(None),
    })?;
    into_tuple(tensor.py(), found)
}

/// The median of each row, which is the last axis, after some passes that take out what is more than `limit` deviations
/// away from it (see [`statistics::clipped_median`]). Only numbers that are to `keep` count. The answer has one number in
/// each row.
#[pyfunction]
fn clipped_medians<'py>(
    tensor: &Bound<'py, PyAny>,
    keep: &Bound<'py, PyAny>,
    limit: f64,
    passes: usize,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some((view, keep)) = with_keep(tensor, keep)? else {
        return Ok(None);
    };
    let medians = tensor.py().detach(|| match view.dtype() {
        DType::Float32 => of_kept::<f32>(&view, &keep, limit, passes).map(Some),
        DType::Float64 => of_kept::<f64>(&view, &keep, limit, passes).map(Some),
        _ => Ok(None),
    })?;
    let medians = medians.map(|medians| medians.into_python(tensor.py(), Library::PyTorch));
    medians.transpose()
}

fn of_kept<T: Real>(view: &View, keep: &View, limit: f64, passes: usize) -> Result<Array> {
    let mut shape = view.shape().to_vec();
    let width = shape.last_mut().map_or(1, |last| std::mem::replace(last, 1));
    let mut medians = vec![T::NAN; shape.iter().product()];
    if width > 0 {
        let rows = view
            .numbers::<T>()?
            .chunks_exact(width)
            .zip(keep.bytes()?.chunks_exact(width));
        let work = medians.iter_mut().zip(rows).collect();
        pool::run_each(work, usize::MAX, |(median, (row, keep))| {
            let kept = row.iter().zip(keep).filter(|(_, keep)| **keep != 0);
            *median = statistics::clipped_median(&mut kept.map(|(x, _)| *x).collect::<Vec<_>>(), limit, passes);
            Ok::<_, Error>(())
        })?;
    }
    Array::of(&medians, &shape)
}

/// At how many places two tensors differ (see [`statistics::count_differences`]). With a tolerance that is not 0, real
/// numbers may be as far apart (see [`statistics::count_distant`]). Numbers of two types are compared as `float64`, or if
/// both are integers, as they are. The answer is None for other shapes, and if we do not know a type.
#[pyfunction]
#[pyo3(signature = (one, other, *, relative=0.0, absolute=0.0))]
fn count_differences(
    one: &Bound<'_, PyAny>,
    other: &Bound<'_, PyAny>,
    relative: f64,
    absolute: f64,
) -> PyResult<Option<usize>> {
    let (a, b) = (View::of(one)?, View::of(other)?);
    let has_gaps = |view: &View| view.is_swapped() || !view.is_contiguous();
    if has_gaps(&a) || has_gaps(&b) || a.shape() != b.shape() {
        return Ok(None);
    } else if a.dtype() != b.dtype() {
        let found = one.py().detach(|| count_between_types(&a, &b, relative, absolute));
        return Ok(found?);
    }
    macro_rules! of_types {
        ($($dtype:ident = $type:ty),*; $($real:ident = $real_type:ty),*) => {
            one.py().detach(|| match a.dtype() {
                $(DType::$dtype => {
                    Ok(Some(statistics::count_differences::<$type>(a.numbers()?, b.numbers()?)))
                })*
                $(DType::$real if relative == 0.0 && absolute == 0.0 => {
                    Ok(Some(statistics::count_differences::<$real_type>(a.numbers()?, b.numbers()?)))
                }
                DType::$real => {
                    let (relative, absolute) = (relative as $real_type, absolute as $real_type);
                    Ok(Some(statistics::count_distant(a.numbers()?, b.numbers()?, relative, absolute)))
                })*
                _ => Ok(None),
            })
        };
    }
    of_types!(
        UInt8 = u8,
        Int8 = i8,
        UInt16 = u16,
        Int16 = i16,
        UInt32 = u32,
        Int32 = i32,
        UInt64 = u64,
        Int64 = i64;
        Float32 = f32,
        Float64 = f64
    )
}

fn count_between_types(one: &View, other: &View, relative: f64, absolute: f64) -> Result<Option<usize>> {
    let count = one.shape().iter().product::<usize>();
    let parts = (0..count).step_by(PIECE).collect::<Vec<_>>();
    let mut found = vec![Some(0); parts.len()];
    let tasks = parts.into_iter().zip(&mut found).collect();
    pool::run_each(tasks, pool::available(), |(from, found)| {
        *found = match (integers(one, from)?, integers(other, from)?) {
            (Some(one), Some(other)) => Some(one.iter().zip(&other).filter(|(a, b)| a != b).count()),
            _ => match (reals(one, from)?, reals(other, from)?) {
                (Some(one), Some(other)) => Some(statistics::count_distant(&one, &other, relative, absolute)),
                _ => None,
            },
        };
        Ok::<_, Error>(())
    })?;
    Ok(found.into_iter().sum())
}

/// A piece of the numbers in a type that has room for all of them, or None for types that this does not know.
macro_rules! widened {
    ($name:ident, $wide:ty, $convert:expr, $($dtype:ident = $type:ty),*) => {
        fn $name(view: &View, from: usize) -> Result<Option<Vec<$wide>>> {
            Ok(match view.dtype() {
                $(DType::$dtype => {
                    let numbers = view.numbers::<$type>()?.iter().skip(from).take(PIECE);
                    Some(numbers.map(|&number| $convert(number)).collect())
                })*
                _ => None,
            })
        }
    };
}
widened!(
    integers,
    i128,
    i128::from,
    UInt8 = u8,
    Int8 = i8,
    UInt16 = u16,
    Int16 = i16,
    UInt32 = u32,
    Int32 = i32,
    UInt64 = u64,
    Int64 = i64
);
widened!(
    reals,
    f64,
    Number::to_f64,
    UInt8 = u8,
    Int8 = i8,
    UInt16 = u16,
    Int16 = i16,
    UInt32 = u32,
    Int32 = i32,
    UInt64 = u64,
    Int64 = i64,
    Float32 = f32,
    Float64 = f64
);

/// How many numbers of an image are not finite, and of all others the least, the greatest, their mean, their standard
/// deviation and their median, computed in 64 bits. The first two are as exact as the image. All five are None if no
/// number is finite.
#[pyfunction]
fn image_statistics<'py>(tensor: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let view = View::of(tensor)?;
    if view.is_swapped() || !view.is_contiguous() {
        return Ok(None);
    }
    macro_rules! of_type {
        ($($dtype:ident = $type:ty),*) => {
            match view.dtype() {
                $(DType::$dtype => of_image::<$type>(tensor.py(), &view).map(Some),)*
                _ => Ok(None),
            }
        };
    }
    of_type!(
        UInt8 = u8,
        Int8 = i8,
        UInt16 = u16,
        Int16 = i16,
        UInt32 = u32,
        Int32 = i32,
        UInt64 = u64,
        Int64 = i64,
        Float32 = f32,
        Float64 = f64
    )
}

fn of_image<'py, T>(py: Python<'py>, view: &View) -> PyResult<Bound<'py, PyTuple>>
where
    T: statistics::Number + IntoPyObject<'py>,
{
    let found = py.detach(|| statistics::summary(view.numbers::<T>()?))?;
    match found {
        None => (
            view.count(),
            None::<f64>,
            None::<f64>,
            None::<f64>,
            None::<f64>,
            None::<f64>,
        )
            .into_pyobject(py),
        Some(Summary {
            bad,
            min,
            max,
            mean,
            deviation,
            median,
        }) => (bad, min, max, mean, deviation, median).into_pyobject(py),
    }
}
