//! Pixels of images: whole ones, parts of one, and many at once.

use std::sync::Arc;

use bolide::Image;
use bolide::numbers::Type;
use bolide_base::{Array, DType, Error, Result, pool, stores};

use crate::{Fits, Needs, Which, about, names};

/// The type of the numbers that a caller gets for those of an image.
pub fn dtype(to: Type) -> DType {
    match to {
        Type::U8 => DType::UInt8,
        Type::I8 => DType::Int8,
        Type::U16 => DType::UInt16,
        Type::I16 => DType::Int16,
        Type::U32 => DType::UInt32,
        Type::I32 => DType::Int32,
        Type::U64 => DType::UInt64,
        Type::I64 => DType::Int64,
        Type::F32 => DType::Float32,
        Type::F64 => DType::Float64,
    }
}

/// The type of the values of an image, or with `is_raw` that of the numbers in the file, without BSCALE and BZERO.
fn type_of(image: &Image, is_raw: bool) -> Type {
    let layout = image.layout();
    if is_raw { layout.kind.into() } else { layout.values }
}

fn failed(image: &Image, error: &bolide::Error) -> Error {
    let what = if image.layout().is_compressed {
        "compressed tile data is truncated or corrupt: "
    } else {
        ""
    };
    Error::File(format!("Error reading image data: {what}{error}"))
}

/// All pixels of an image.
pub fn read_whole(image: &Image, is_raw: bool, threads: usize) -> Result<Array> {
    read_one_of(1, image, is_raw, threads)
}

/// The same for one of so many images that somebody reads one after the other.
fn read_one_of(count: usize, image: &Image, is_raw: bool, threads: usize) -> Result<Array> {
    let (to, shape) = (type_of(image, is_raw), &image.layout().grid.shape);
    let place = image.place(to, is_raw).unwrap_or(0);
    let mut array = Array::for_bytes_at(place, dtype(to), shape)?;
    let (start, is_long) = (vec![0; shape.len()], stores::pays_for_each(array.bytes_mut(), count));
    image
        .read_with(to, is_raw, &start, shape, threads, is_long, array.bytes_mut())
        .map_err(|error| failed(image, &error))?;
    Ok(array)
}

/// The pixels from the corner `(x, y)` to the one before `(right, bottom)`, or as many of them as the image has. An
/// image with one axis is a row.
pub fn read_window(image: &Image, [x, y, right, bottom]: [i64; 4]) -> Result<Array> {
    let mut shape = image.layout().grid.shape.clone();
    let (axes, mut start) = (shape.len(), vec![0; shape.len()]);
    let mut cut = |axis: usize, first: i64, end: i64| {
        start[axis] = first.max(0);
        shape[axis] = end.min(shape[axis] as i64).saturating_sub(start[axis]).max(0) as usize;
    };
    match axes {
        0 => {}
        1 if y > 0 || bottom < 1 => cut(0, 0, 0),
        1 => cut(0, x, right),
        _ => {
            cut(axes - 1, x, right);
            cut(axes - 2, y, bottom);
        }
    }
    let to = type_of(image, false);
    let mut array = Array::new(dtype(to), &shape)?;
    let done = if array.bytes().is_empty() {
        image.look_at_file()
    } else {
        image.read(to, false, &start, &shape, pool::available(), array.bytes_mut())
    };
    done.map_err(|error| failed(image, &error))?;
    Ok(array)
}

/// Parts of the same size, at any places of an image. Of an image with more than two axes, each has all planes.
pub struct Cutouts {
    image: Arc<Image>,
    starts: Vec<i64>,
    /// The number of cutouts, and the size of each.
    pub shape: Vec<usize>,
}

impl Cutouts {
    /// `corners` holds the first column and row of each. All have to lie inside of the image.
    pub fn new(image: Arc<Image>, corners: &[i64], width: i64, height: i64) -> Result<Cutouts> {
        check_axes(&image)?;
        let (starts, of_each) = boxes(&image.layout().grid.shape, corners, [width, height])?;
        let shape = [&[corners.len() / 2][..], &of_each].concat();
        Ok(Cutouts { image, starts, shape })
    }

    /// The type of the pixels in an output with numbers of this type, if they can be read straight into it.
    pub fn type_for(&self, output: DType) -> Option<Type> {
        let types = [type_of(&self.image, false), Type::F32, Type::F64];
        types.into_iter().find(|&to| dtype(to) == output)
    }

    pub fn read(&self, threads: usize) -> Result<Array> {
        let to = type_of(&self.image, false);
        let mut array = Array::new(dtype(to), &self.shape)?;
        self.read_into(to, array.bytes_mut(), threads)?;
        Ok(array)
    }

    pub fn read_into(&self, to: Type, out: &mut [u8], threads: usize) -> Result<()> {
        let done = if out.is_empty() {
            self.image.look_at_file()
        } else {
            self.image.read(to, false, &self.starts, &self.shape[1..], threads, out)
        };
        done.map_err(|error| failed(&self.image, &error))
    }
}

/// The first pixel of each box, with a number for every axis of the image, and the size of all of them. An image with more
/// than two axes gives all of its planes. `corners` holds the first column and row of each box, and `size` the number of
/// columns and rows.
pub(crate) fn boxes(of_image: &[usize], corners: &[i64], [width, height]: [i64; 2]) -> Result<(Vec<i64>, Vec<usize>)> {
    let (Ok(wide), Ok(high)) = (usize::try_from(width), usize::try_from(height)) else {
        return Err(Error::Argument("the size of a cutout cannot be negative".into()));
    };
    let [outer @ .., rows, columns] = of_image else {
        return Err(Error::Argument("a cutout needs an image with two axes".into()));
    };
    let (axes, most) = (of_image.len(), (*columns as i64, *rows as i64));
    let (corners, _) = corners.as_chunks::<2>();
    let mut starts = vec![0; corners.len() * axes];
    for (i, (&[x, y], start)) in corners.iter().zip(starts.chunks_exact_mut(axes)).enumerate() {
        if x < 0 || y < 0 || x > most.0 - width || y > most.1 - height {
            return Err(Error::Argument(format!(
                "cutout {i} with {width} x {height} pixels at x = {x}, y = {y} reaches outside of the image with {} x {} \
                 pixels; pass fill= to give the pixels outside a value",
                most.0, most.1
            )));
        }
        (start[axes - 1], start[axes - 2]) = (x, y);
    }
    Ok((starts, [outer, &[high, wide]].concat()))
}

/// The number of axes, which has to be two for a cutout.
pub fn check_axes(image: &Image) -> Result<usize> {
    let axes = image.layout().grid.shape.len();
    if axes < 2 {
        return Err(Error::File("SubsetReader requires at least 2D image HDU".into()));
    }
    Ok(axes)
}

/// The image in an HDU of a file, which has rows and columns.
pub fn open_with_two_axes(name: &str, hdu: &Which, needs: Needs) -> Result<Arc<Image>> {
    let image = Fits::open_image_of(name, hdu, needs)?;
    check_axes(&image)?;
    Ok(image)
}

/// The pixels of an image if there is one, or else nothing. Without `hdu`, it is the first HDU with any data.
pub fn read_if_there(name: &str, hdu: Option<Which>, is_raw: bool) -> Option<Array> {
    if !names::is_plain(name) {
        return None;
    }
    let hdu = match hdu {
        Some(hdu) => hdu,
        None => Which::Number(about::first_with_data(&Fits::open(name).ok()?).ok()??),
    };
    let image = Fits::open_image_of(name, &hdu, Needs::All).ok()?;
    read_whole(&image, is_raw, pool::available()).ok()
}

/// Cutouts of an image if there is one that has them all, or else nothing.
pub fn cut_if_there(
    name: &str,
    hdu: &Which,
    corners: &[i64],
    width: i64,
    height: i64,
    threads: usize,
) -> Option<Array> {
    if !names::is_plain(name) || corners.is_empty() {
        return None;
    }
    let size = [width, height];
    let image = Fits::open_image_of(name, hdu, Needs::Boxes { corners, size }).ok()?;
    Cutouts::new(image, corners, width, height).ok()?.read(threads).ok()
}

/// The images in the same HDU of many files.
pub fn read_files(names: &[String], hdu: i64) -> Result<Vec<Array>> {
    let threads = pool::available();
    // With fewer files than threads, all threads read one file after the other.
    let (files, of_each) = if names.len() < threads {
        (1, threads)
    } else {
        (threads, 1)
    };
    let mut arrays: Vec<Option<Array>> = names.iter().map(|_| None).collect();
    pool::run_each(names.iter().zip(&mut arrays).collect(), files, |(name, array)| {
        let image = Fits::open_image_of(name, &Which::Number(hdu), Needs::All);
        let read = image.and_then(|image| read_one_of(names.len(), &image, false, of_each));
        *array = Some(read.map_err(|error| error.at(format_args!("Error reading {name}")))?);
        Ok(())
    })?;
    Ok(arrays.into_iter().flatten().collect())
}

/// The images in some HDUs of one version of a file.
pub fn read_hdus(fits: &Fits, name: &str, hdus: &[Which], is_raw: bool) -> Result<Vec<Array>> {
    let read = |hdu: &Which| {
        let image = fits.number(hdu).and_then(|number| fits.image(number));
        let array = image.and_then(|image| read_whole(&image, is_raw, pool::available()));
        array.map_err(|error| error.at(format_args!("Error reading {name} HDU {hdu}")))
    };
    hdus.iter().map(read).collect()
}
