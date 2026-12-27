//! Pixels of images: whole ones, parts of one, and many at once.

use std::ops::Range;
use std::sync::Arc;

use bolide::Image;
use bolide::numbers::Type;
use bolide_base::steady::{self, steady};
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

/// What somebody gets who reads an image: the type and the shape of its numbers.
pub fn kind_of(image: &Image, is_raw: bool) -> (DType, &[usize]) {
    (dtype(type_of(image, is_raw)), &image.layout().grid.shape)
}

/// The size of all of them.
pub fn bytes_of(image: &Image, is_raw: bool) -> usize {
    let (dtype, shape) = kind_of(image, is_raw);
    dtype.size() * shape.iter().product::<usize>()
}

/// An image in parts of up to so many pixels, for [`read_part`]. There are none if it takes less time to read all of it at
/// once.
pub fn parts(image: &Image, most: usize) -> Result<Vec<(Vec<i64>, Vec<usize>)>> {
    // From a disk, a part of a long image comes more slowly than all of it.
    let is_near = image.is_near().map_err(|error| failed(image, &error))?;
    Ok(if is_near {
        image.layout().grid.parts(most)
    } else {
        Vec::new()
    })
}

pub fn read_part(image: &Image, is_raw: bool, (start, shape): &(Vec<i64>, Vec<usize>), out: &mut [u8]) -> Result<()> {
    let (to, threads) = (type_of(image, is_raw), pool::available());
    let done = image.read_with(to, is_raw, start, shape, threads, false, out);
    done.map_err(|error| failed(image, &error))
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
    pub image: Arc<Image>,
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
        let types = [self.values(), Type::F32, Type::F64];
        types.into_iter().find(|&to| dtype(to) == output)
    }

    pub fn read(&self, threads: usize) -> Result<Array> {
        let to = self.values();
        let mut array = Array::new(dtype(to), &self.shape)?;
        self.read_into(to, array.bytes_mut(), threads)?;
        Ok(array)
    }

    pub fn read_into(&self, to: Type, out: &mut [u8], threads: usize) -> Result<()> {
        self.read_some(0..self.shape[0], to, out, threads)
    }

    /// The same for some of the cutouts, and an output that has no room for others.
    pub fn read_some(&self, which: Range<usize>, to: Type, out: &mut [u8], threads: usize) -> Result<()> {
        let shape = &self.shape[1..];
        let done = if out.is_empty() {
            self.image.look_at_file()
        } else {
            let starts = &self.starts[which.start * shape.len()..which.end * shape.len()];
            self.image.read(to, false, starts, shape, threads, out)
        };
        done.map_err(|error| failed(&self.image, &error))
    }

    /// The type of their pixels, if nobody asks for another one.
    pub fn values(&self) -> Type {
        type_of(&self.image, false)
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

/// An image if there is one, or else nothing. Without `hdu`, it is the first HDU with any data.
pub fn open_if_there(name: &str, hdu: Option<&Which>) -> Option<Arc<Image>> {
    if !names::is_plain(name) {
        return None;
    }
    let first = |fits: &Fits| about::first_with_data(fits);
    let first = || Some(Which::Number(Fits::open(name).ok()?.make(first).ok()??));
    let found = if hdu.is_none() { first() } else { None };
    Fits::open_image_of(name, hdu.or(found.as_ref())?, Needs::All).ok()
}

/// Cutouts of an image if there is one that has them all, or else nothing.
pub fn cutouts_if_there(name: &str, hdu: &Which, corners: &[i64], width: i64, height: i64) -> Option<Cutouts> {
    if !names::is_plain(name) || corners.is_empty() {
        return None;
    }
    let size = [width, height];
    let image = Fits::open_image_of(name, hdu, Needs::Boxes { corners, size }).ok()?;
    Cutouts::new(image, corners, width, height).ok()
}

/// The images in the same HDU of many files.
pub fn read_files(names: &[String], hdu: i64) -> Result<Vec<Array>> {
    let (files, of_each) = threads_for(names.len());
    let mut arrays: Vec<Option<Array>> = names.iter().map(|_| None).collect();
    pool::run_each(names.iter().zip(&mut arrays).collect(), files, |(name, array)| {
        let read = steady(|| {
            let image = Fits::open_image_of(name, &Which::Number(hdu), Needs::All)?;
            read_one_of(names.len(), &image, false, of_each)
        });
        *array = Some(read.map_err(|error| error.at(format_args!("Error reading {name}")))?);
        Ok(())
    })?;
    Ok(arrays.into_iter().flatten().collect())
}

/// The images in the same HDUs of many files as one array. All of them have the type and the shape of the first one.
pub struct Stack<'a> {
    names: &'a [String],
    hdus: &'a [Which],
    to: Type,
    /// The sides of each image.
    sides: Vec<usize>,
}

impl<'a> Stack<'a> {
    /// It is None if the first file has no image there, or one without pixels, or if it cannot be read.
    pub fn of(names: &'a [String], hdus: &'a [Which]) -> Option<Stack<'a>> {
        if !names.iter().all(|name| names::is_plain(name)) {
            return None;
        }
        let first = Fits::open_image_of(names.first()?, hdus.first()?, Needs::All).ok()?;
        let sides = first.layout().grid.shape.clone();
        (!sides.contains(&0)).then(|| Stack {
            names,
            hdus,
            to: type_of(&first, false),
            sides,
        })
    }

    pub fn dtype(&self) -> DType {
        dtype(self.to)
    }

    /// The files, the HDUs of each, and the sides of an image.
    pub fn shape(&self) -> Vec<usize> {
        [&[self.names.len(), self.hdus.len()], &self.sides[..]].concat()
    }

    pub fn read_into(&self, out: &mut [u8]) -> Result<()> {
        let of_each = self.to.size() * self.sides.iter().product::<usize>();
        let count = self.names.len() * self.hdus.len();
        if out.len() != of_each * count {
            return Err(Error::Argument(
                "the output does not have the size of these images".into(),
            ));
        }
        let is_long = stores::pays(out);
        let (images, threads) = threads_for(count);
        let which = self
            .names
            .iter()
            .flat_map(|name| self.hdus.iter().map(move |hdu| (name, hdu)));
        let parts = which.zip(out.chunks_exact_mut(of_each)).collect();
        pool::run_each(parts, images, |((name, hdu), out)| {
            steady(|| {
                let image = Fits::open_image_of(name, hdu, Needs::All)?;
                if type_of(&image, false) != self.to || image.layout().grid.shape != self.sides {
                    return Err(Error::File(format!(
                        "{name} has an image that is not like the first one"
                    )));
                }
                let start = vec![0; self.sides.len()];
                let done = image.read_with(self.to, false, &start, &self.sides, threads, is_long, out);
                done.map_err(|error| failed(&image, &error))
                    .map(|()| steady::filled(out))
            })
            .map(drop)
        })
    }
}

/// How many of so many images to read at the same time, and with how many threads each. With fewer images than threads, all
/// threads read one after the other.
fn threads_for(images: usize) -> (usize, usize) {
    let threads = pool::available();
    if images < threads { (1, threads) } else { (threads, 1) }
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
