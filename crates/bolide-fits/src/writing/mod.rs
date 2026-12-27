//! New files, and changes to files that exist.
//!
//! `bolide-compat` knows where everything is in a file and what follows from a change, as CFITSIO does. What takes time
//! happens here: threads bring pixels, rows and arrays into the form of the file, and each writes its own pieces.
//!
//! Everything that can be wrong with what the caller has is found before the first byte is written.

pub mod boxes;
pub mod cards;
pub mod columns;
pub mod images;
pub mod packed;
pub mod rows;
pub mod splice;
pub mod sums;
pub mod tables;
pub mod texts;

use std::fs::{self, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use bolide_base::{Error, Result, Version, pool};
use bolide_compat::errors::{Done, Fail};
use bolide_compat::file::File;
use bolide_compat::storage::Storage;
use bolide_compat::structure::{DATA_UNDEFINED, IMAGE_HDU};
use bolide_compat::{errors, status};

use crate::fits::BLOCK;
use crate::{Fits, checksums, fits, names};

/// Why something could not be written.
pub(crate) fn failed(what: impl std::fmt::Display, fail: Fail) -> Error {
    let Error::File(text) = fits::error(what, fail) else {
        unreachable!("it is always the file")
    };
    Error::Internal(text)
}

/// Create a file where none is.
pub fn create(path: &str) -> Result<File> {
    names::refuse_programs(path)?;
    let begin = Instant::now();
    let file = OpenOptions::new().read(true).write(true).create_new(true).open(path);
    let file = file.map_err(|error| Error::Internal(format!("Could not create FITS file {path}: {error}")))?;
    begin_with(file, path, begin)
}

/// Write to a file that was just created. Its name should be one that [`names::refuse_programs`] accepts.
pub fn begin_with(file: std::fs::File, path: &str, begin: Instant) -> Result<File> {
    Ok(File::new(path.as_bytes(), storage(file, path, begin)?, true))
}

/// Add HDUs to a file that exists, and ends with whole blocks. What it has already does not change.
pub fn append(path: &str) -> Result<File> {
    let begin = Instant::now();
    let file = OpenOptions::new().read(true).write(true).open(path);
    let storage = storage(file.map_err(|error| Error::io(path.as_ref(), &error))?, path, begin)?;
    if storage.size() == 0 || storage.size() % BLOCK != 0 {
        return Err(Error::File(format!(
            "{path}: nothing can follow a file that does not end with a whole block"
        )));
    }
    Ok(File::behind(path.as_bytes(), storage))
}

fn storage(file: std::fs::File, path: &str, begin: Instant) -> Result<Storage> {
    errors::clear();
    let mut storage = Storage::disk(file, begin).map_err(|error| Error::io(path.as_ref(), &error))?;
    storage.threads = pool::available();
    Ok(storage)
}

/// Open a file to change one of its HDUs, counted from the one that the name asks for. `what` says what for. A name means
/// the same as for a reader, except that nobody can change a section of an image.
pub fn change(path: &str, hdu: usize, what: &str) -> Result<File> {
    let file = open(path, hdu, what)?;
    refuse_short_data(&file, path, hdu)?;
    Ok(file)
}

/// The same for the header of the last HDU, in a file that ends with it, and gets the data later.
pub fn change_alone(path: &str, hdu: usize, what: &str) -> Result<File> {
    let mut file = open(path, hdu, what)?;
    file.is_alone = true;
    Ok(file)
}

/// An error if another program has written to a file while somebody has made a new one of it, unless both are the same.
fn check_source(fits: &Fits, new: &fs::File) -> Result<()> {
    let Some(file) = fits.file() else { return Ok(()) };
    let place = |version: Version| (version.device, version.inode);
    if Version::now(new).is_ok_and(|new| place(new) == place(file.opened())) {
        return Ok(());
    }
    file.check_all()
}

fn open(path: &str, hdu: usize, what: &str) -> Result<File> {
    let cannot =
        |why: &dyn std::fmt::Display| Error::Internal(format!("Could not open FITS file {what}: {path}: {why}"));
    let name = names::parse(path)?;
    if name.has_section {
        return names::refuse(
            path,
            "an edit cannot be limited to the section of an image; see write_subset",
        );
    }
    let hdu = if name.rest.is_empty() {
        hdu
    } else {
        hdu.saturating_add(Fits::open(path)?.first())
    };
    errors::clear();
    let begin = Instant::now();
    let file = OpenOptions::new().read(true).write(true).open(name.path);
    let mut storage = file
        .and_then(|file| Storage::disk(file, begin))
        .map_err(|error| cannot(&error))?;
    storage.threads = pool::available();
    let mut start = [0; 2];
    if storage.size() >= 2 && storage.read(0, &mut start).is_ok() && bolide_compat::packed::is_packed(start) {
        return Err(cannot(
            &"it is compressed as a whole, and cannot be changed in its place",
        ));
    }
    let mut file = File::new(path.as_bytes(), storage, true);
    file.begin()
        .map_err(|fail| failed(format_args!("Could not open FITS file {what}: {path}"), fail))?;
    let number = i32::try_from(hdu).ok().and_then(|hdu| hdu.checked_add(1));
    let moved = number
        .ok_or(Fail(status::BAD_HDU_NUM))
        .and_then(|number| file.move_to(number));
    moved.map_err(|fail| failed(format_args!("Could not move to HDU {hdu} of {path}"), fail))?;
    Ok(file)
}

/// Whatever is written into an HDU that ends too early would hide that something is missing.
fn refuse_short_data(file: &File, path: &str, hdu: usize) -> Result<()> {
    let layout = &file.layout;
    if layout.datastart == DATA_UNDEFINED {
        return Ok(());
    }
    // THEAP can count the gap before the heap twice, together with PCOUNT.
    let rows = if layout.hdutype == IMAGE_HDU {
        layout.heapstart
    } else {
        layout.rowlength.saturating_mul(layout.numrows)
    };
    let declared = rows.saturating_add(layout.heapsize);
    let there = (file.storage().size() as i64).saturating_sub(layout.datastart).max(0);
    if there >= declared {
        return Ok(());
    }
    Err(Error::File(format!(
        "{path}: HDU {hdu}: data truncated ({there} of {declared} bytes)"
    )))
}

/// Put everything in order and hand it to the system.
pub fn finish(mut file: File, what: &str) -> Result<()> {
    let mut done = || -> Done {
        file.finish()?;
        file.flush()
    };
    done().map_err(|fail| {
        let end = "the file is incomplete: disk full, quota or file-size limit?";
        failed(format_args!("Failed to finish {what}, {end}"), fail)
    })
}

/// Write DATASUM and CHECKSUM of the current HDU. Somebody may know the sum of its data already.
pub fn set_checksums(file: &mut File, sum: Option<u32>) -> Result<()> {
    file.header.next = 0;
    let done = file.set_checksums_with(sum);
    done.map_err(|fail| failed("Failed to write FITS checksums", fail))
}

/// The same for data that are in the file already, which several threads read.
pub fn sum_up(file: &mut File, threads: usize) -> Result<()> {
    sums::settle(file)?;
    let (range, path) = (
        file.layout.datastart as u64..file.next_start() as u64,
        Path::new("this file"),
    );
    let Some(disk) = file.storage().file() else {
        return set_checksums(file, None);
    };
    let read = |bytes: &mut [u8], at| disk.read_exact_at(bytes, at).map_err(|error| Error::io(path, &error));
    let sum = checksums::sum(range, threads, read, |_| ())?;
    set_checksums(file, Some(sum))
}

/// Put both cards into a header whose data come later, so that it has its final size. [`sum_up`] brings them up to date
/// when the data are there.
pub fn make_room_for_sums(path: &str, hdu: usize, what: &str) -> Result<()> {
    let mut file = change_alone(path, hdu, what)?;
    set_checksums(&mut file, Some(0))?;
    finish(file, what)
}

/// Write DATASUM as the caller has computed it, and bring CHECKSUM up to date if there is one.
pub fn set_datasum(file: &mut File, sum: &str) -> Result<()> {
    file.header.next = 0;
    let mut work = || {
        let sum = bolide_compat::keys::Value::Text(sum.as_bytes());
        file.change_key(b"DATASUM", sum, None)?;
        if file.find("CHECKSUM", 0).is_some() {
            file.update_checksum()?;
        }
        Ok(())
    };
    work().map_err(|fail| failed("Failed to update FITS checksums", fail))
}
