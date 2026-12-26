//! Rows of tables: new ones, other values for old ones, and those that go away.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use bolide_base::{Error, Result};
use bolide_compat::errors::{Done, Fail};
use bolide_compat::file::{File, Insert};
use bolide_compat::keys::Value;
use bolide_compat::storage::Pieces;
use bolide_compat::structure::{ASCII_TBL, BINARY_TBL, Column, IMAGE_HDU, RECORD, find_column};
use bolide_compat::{errors, heap, status, tables};

use super::columns::{Arrays, How, Payload, Put, Ready, Target};
use super::sums::{Moves, Sums, What};
use super::{change, failed, finish};
use crate::checksums::Sum;

/// The largest number in a descriptor of 8 bytes, which has two of them.
pub const MOST_SHORT: u64 = 0x7FFF_FFFF;

/// So many bytes of rows get all of their columns before the next ones do, because they stay in the nearest cache.
const NEAR: usize = 24 << 10;

/// Values for some columns of some rows.
pub struct Batch<'a> {
    pub columns: Vec<(String, Payload<'a>)>,
    pub rows: usize,
    pub stored: Stored,
}

/// The columns whose values are what the file has, whatever TSCAL and TZERO say.
#[derive(Clone, Debug)]
pub enum Stored {
    All,
    Those(Vec<String>),
}

/// How a change is made.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    pub threads: usize,
    /// The heap can have so many bytes before its descriptors get 16 bytes.
    pub most_heap: u64,
    /// Whether the descriptors may get longer. That moves every row, so nobody else should use the file meanwhile.
    pub may_widen: bool,
}

/// Which rows are written.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rows {
    /// Counted from 0.
    pub first: usize,
    pub count: usize,
    /// Whether nothing is in them yet.
    pub are_new: bool,
}

/// The names that readers give to the columns: TTYPE, or COL and the number where there is none, or where another column
/// has the name already.
pub fn names(columns: &[Column]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let name = |(number, column): (usize, &Column)| {
        let mut name = String::from_utf8_lossy(column.name()).into_owned();
        if name.is_empty() || seen.contains(&name) {
            let made = format!("COL{number}");
            let more = (1..).map(|k| format!("{made}_{k}"));
            name = std::iter::once(made.clone())
                .chain(more)
                .find(|name| !seen.contains(name))
                .expect("one is free");
        }
        seen.insert(name.clone());
        name
    };
    (1..).zip(columns).map(name).collect()
}

/// The index of a column: the one that readers call so, or else the one that CFITSIO finds, for which `a` is `A`.
fn find(file: &File, names: &[String], name: &str) -> Option<usize> {
    if let Some(index) = names.iter().position(|other| other == name) {
        return Some(index);
    }
    match find_column(&file.columns, name.as_bytes(), false) {
        (number @ 1.., Ok(())) => Some(number as usize - 1),
        _ => {
            errors::clear();
            None
        }
    }
}

/// Write a batch of rows, for which there is room already unless they come behind the last one.
pub(super) fn write(file: &mut File, batch: Batch<'_>, rows: Rows, way: Way, what: &str) -> Result<bool> {
    let names = names(&file.columns);
    let mut columns = BTreeMap::new();
    let mut added: u64 = 0;
    let mut is_too_long = false;
    for (name, payload) in batch.columns {
        let index = find(file, &names, &name);
        let index = index.ok_or_else(|| Error::Internal(format!("Column not found for {what}: {name}")))?;
        let column = &file.columns[index];
        if let Payload::Arrays(arrays) = &payload
            && column.tdatatype < 0
        {
            let is_short = !column.format().contains(&b'Q');
            for row in arrays {
                let count = row.count() as i64;
                let bytes = heap::bytes(column.tdatatype, count).unwrap_or(i64::MAX);
                added = added.saturating_add(bytes as u64);
                is_too_long |= is_short && count as u64 > way.most_heap;
            }
        }
        if columns.insert(index, (name, payload)).is_some() {
            return Err(Error::Argument(format!(
                "{what}: a column has two names here: {}",
                names[index]
            )));
        }
    }
    let is_short = |index: &usize| {
        let column = &file.columns[*index];
        column.tdatatype < 0 && !column.format().contains(&b'Q')
    };
    let heap = (file.layout.heapsize.max(0) as u64).saturating_add(added);
    if columns.keys().any(is_short) && (is_too_long || heap > way.most_heap) {
        if !way.may_widen {
            return Ok(false);
        }
        widen(file).map_err(|fail| failed("Failed to make room for long arrays", fail))?;
    }

    let mut ready = Vec::new();
    for (index, (name, payload)) in columns {
        let is_stored = match &batch.stored {
            Stored::All => true,
            Stored::Those(stored) => stored.contains(&name),
        };
        let target = Target {
            index,
            name: &name,
            is_stored,
            what,
        };
        ready.push(target.prepare(file, payload, rows.count)?);
    }
    if rows.count == 0 {
        return Ok(true);
    }
    let has_arrays = ready.iter().any(|column| matches!(column, Ready::Arrays(_)));
    let cannot = |fail| failed(format_args!("Failed to write rows of a FITS table ({what})"), fail);
    if rows.are_new {
        make_room(file, rows, has_arrays).map_err(cannot)?;
    }
    let done = put(file, ready, rows, None, way.threads, what);
    if done.is_err() && rows.are_new {
        // Then the table is again as it was.
        let _ = tables::delete_rows(file, rows.first as i64 + 1, rows.count as i64);
        errors::clear();
    }
    done.map(|()| true)
}

/// Insert new rows. Behind the last row of a file, nothing is in the way unless there is a heap.
fn make_room(file: &mut File, rows: Rows, needs_heap: bool) -> Done {
    let (first, count) = (rows.first as i64, rows.count as i64);
    let layout = &file.layout;
    if first >= layout.numrows && file.is_last && layout.heapsize == 0 && !needs_heap {
        tables::grow(file, first + count)
    } else {
        tables::insert_rows(file, first, count)
    }
}

/// Write columns that are ready into rows that the table has. `sum` gets what is written.
pub(super) fn put(
    file: &mut File,
    ready: Vec<Ready<'_>>,
    rows: Rows,
    sum: Option<&Sum>,
    threads: usize,
    what: &str,
) -> Result<()> {
    let (mut cells, mut arrays) = (Vec::new(), Vec::new());
    for column in ready {
        match column {
            Ready::Cells(put) => cells.push(put),
            Ready::Arrays(column) => arrays.push(column),
        }
    }
    let mut work = || {
        // Arrays come first, so that no row ever points to something that is not there.
        if !arrays.is_empty() {
            cells.extend(put_arrays(file, &arrays, rows, sum, threads)?);
        }
        put_cells(file, &cells, rows, sum, threads)
    };
    work().map_err(|fail| failed(format_args!("Failed to write rows of a FITS table ({what})"), fail))
}

fn put_cells(file: &mut File, cells: &[Put<'_>], rows: Rows, sum: Option<&Sum>, threads: usize) -> Done {
    let row = file.layout.rowlength.max(0) as usize;
    let Some(begin) = cells.iter().map(|put| put.start).min().filter(|_| row > 0) else {
        return Ok(());
    };
    let end = cells.iter().map(|put| put.start + put.size).max().unwrap_or(row);
    let is_whole = cells.iter().map(|put| put.size).sum::<usize>() == row;
    let keeps = !is_whole && !rows.are_new;
    // Nothing outside of the cells has to be read when the rest of the rows stays.
    let (skipped, end) = if keeps { (begin, end) } else { (0, row) };
    let length = (rows.count - 1) * row + end - skipped;
    let at = file.layout.datastart as u64 + (rows.first * row + skipped) as u64;
    let blank = if file.layout.hdutype == ASCII_TBL { b' ' } else { 0 };
    let pieces = Pieces {
        unit: row,
        keeps,
        threads,
    };
    let at_once = (NEAR / row).max(1);
    file.put_pieces(at, length, pieces, |from, out| {
        if !is_whole && !keeps {
            out.fill(blank);
        }
        let mut room = Vec::new();
        let count = out.len().div_ceil(row);
        for first in (0..count).step_by(at_once) {
            for put in cells {
                let rows = at_once.min(count - first);
                put.write(
                    from / row + first,
                    rows,
                    &mut out[first * row..],
                    row,
                    skipped,
                    &mut room,
                );
            }
        }
        if let Some(sum) = sum {
            sum.add(from, out);
        }
    })
}

/// Where an array is in the heap, and how many bytes it has there.
struct Place {
    count: u64,
    offset: u64,
    bytes: u64,
}

/// Write arrays into the heap. What is left to write are the cells that say where they are.
fn put_arrays<'a>(
    file: &mut File,
    columns: &[Arrays<'_>],
    rows: Rows,
    sum: Option<&Sum>,
    threads: usize,
) -> Done<Vec<Put<'a>>> {
    tables::check_heap(file)?;
    let size = file.layout.heapsize.max(0) as u64;
    let mut end = size;
    let mut all = Vec::new();
    for column in columns {
        // An array that is not longer than the old one takes its place.
        let mut old = Vec::new();
        if !rows.are_new {
            let number = file
                .columns
                .iter()
                .position(|other| other.tbcol == column.start as i64)
                .unwrap_or(0)
                + 1;
            heap::descriptors(file, number as i32, rows.first as i64 + 1, rows.count as i64, |place| {
                old.push(place)
            })?;
        }
        let place = |row: usize| {
            let (count, bytes) = column.size(row);
            let old = old.get(row).and_then(|old| {
                let room = u64::try_from(heap::bytes(column.code, old.length)?).ok()?;
                let offset = u64::try_from(old.offset).ok()?;
                (room >= bytes && offset.checked_add(room)? <= size).then_some(offset)
            });
            let offset = old.unwrap_or(end);
            if old.is_none() {
                end += bytes;
            }
            Place { count, offset, bytes }
        };
        all.push((0..column.rows.len()).map(place).collect::<Vec<_>>());
    }
    let start = file.layout.datastart + file.layout.heapstart;
    let behind = i64::try_from(end)
        .ok()
        .and_then(|end| end.checked_add(start))
        .ok_or(Fail(status::BAD_HEAP_PTR))?;
    if !file.is_last && behind > file.next_start() {
        file.insert_blocks((behind - 1 - file.next_start()) / RECORD + 1, Insert::Data)?;
    }
    file.layout.heapsize = end as i64;
    let heap = file.layout.heapstart as usize;

    let mut cells = Vec::new();
    for (column, places) in columns.iter().zip(all) {
        let mut first = 0;
        // Arrays that lie side by side are written together.
        for run in places.chunk_by(|a, b| a.offset + a.bytes == b.offset) {
            let begins = run[0].offset;
            let length = run[run.len() - 1].offset + run[run.len() - 1].bytes - begins;
            let pieces = Pieces {
                unit: column.unit(),
                keeps: false,
                threads,
            };
            file.put_pieces(start as u64 + begins, length as usize, pieces, |from, out| {
                let mut at = begins + from as u64;
                let mut row = run.partition_point(|place| place.offset + place.bytes <= at);
                let mut rest = &mut *out;
                while !rest.is_empty() {
                    let skipped = (at - run[row].offset) as usize;
                    let here = (run[row].bytes as usize - skipped).min(rest.len());
                    let (out, more) = rest.split_at_mut(here);
                    column.write(first + row, skipped, out);
                    (rest, at, row) = (more, at + here as u64, row + 1);
                }
                if let Some(sum) = sum {
                    sum.add(heap + (begins as usize) + from, out);
                }
            })?;
            first += run.len();
        }
        cells.push(Put {
            name: column.name.clone(),
            start: column.start,
            size: if column.is_long { 16 } else { 8 },
            how: How::Places {
                // An array without numbers is nowhere.
                places: places
                    .iter()
                    .map(|place| (place.count, if place.count > 0 { place.offset } else { 0 }))
                    .collect(),
                is_long: column.is_long,
            },
            missing: Default::default(),
        });
    }
    Ok(cells)
}

/// Make all descriptors of a table 16 bytes long. The rows get longer, and the heap moves with them.
fn widen(file: &mut File) -> Done {
    // The header has to know all rows and the whole heap, because the layout is read from it again in the end.
    file.redefine()?;
    if file.layout.hdutype != BINARY_TBL {
        return Err(Fail(status::NOT_TABLE));
    }
    let row = file.layout.rowlength;
    let is_short = |column: &Column| column.tdatatype < 0 && !column.format().contains(&b'Q');
    // Each cell with its first byte, and whether it is a descriptor that gets longer.
    let starts: Vec<_> = file
        .columns
        .iter()
        .map(|column| (column.tbcol, is_short(column)))
        .collect();
    let ends = starts.iter().skip(1).map(|&(start, _)| start).chain([row]);
    let cells: Vec<_> = starts
        .iter()
        .zip(ends)
        .map(|(&(start, wide), end)| (start as usize..end as usize, wide))
        .collect();
    if cells.iter().any(|(cell, wide)| *wide && cell.len() != 8) {
        return Err(Fail(status::BAD_TFORM));
    }
    let numbers: Vec<_> = (1..)
        .zip(&cells)
        .filter(|(_, (_, wide))| *wide)
        .map(|(number, _): (i32, _)| number)
        .collect();
    let (rows, new_row) = (file.layout.numrows, row + 8 * numbers.len() as i64);
    let more = (new_row - row) * rows;
    if more > 0 {
        let layout = &file.layout;
        let end = layout.heapstart + layout.heapsize;
        let free = (end + RECORD - 1) / RECORD * RECORD - end;
        let missing = (more - free).max(0);
        file.insert_blocks((missing + RECORD - 1) / RECORD, Insert::Data)?;
        let (start, heap, size) = (file.layout.datastart, file.layout.heapstart, file.layout.heapsize);
        if size > 0 {
            file.shift(start + heap, size, more)?;
        }
        file.layout.heapstart += more;
        if file.find("THEAP", 0).is_some() {
            file.header.next = 0;
            file.change_key(b"THEAP", Value::Integer(heap + more), None)?;
        }
        // From the last row to the first one, so that no row is overwritten before it was read.
        let at_once = ((4 << 20) / new_row).max(1);
        let mut last = rows;
        while last > 0 {
            let first = (last - at_once).max(0);
            let mut old = vec![0; ((last - first) * row) as usize];
            file.read_at((start + first * row) as u64, &mut old)?;
            let mut new = Vec::with_capacity(((last - first) * new_row) as usize);
            for old in old.chunks_exact(row as usize) {
                for (cell, wide) in &cells {
                    let cell = &old[cell.clone()];
                    if *wide {
                        for half in cell.as_chunks::<4>().0 {
                            new.extend_from_slice(&[0; 4]);
                            new.extend_from_slice(half);
                        }
                    } else {
                        new.extend_from_slice(cell);
                    }
                }
            }
            file.write_at((start + first * new_row) as u64, &new)?;
            last = first;
        }
    }
    for number in numbers {
        let name = format!("TFORM{number}").into_bytes();
        file.header.next = 0;
        let format = file.header.text(&name)?;
        let long: Vec<_> = format
            .iter()
            .map(|&c| if c.eq_ignore_ascii_case(&b'P') { b'Q' } else { c })
            .collect();
        file.header.next = 0;
        file.change_key(&name, Value::Text(&long), None)?;
    }
    file.header.next = 0;
    file.change_key(b"NAXIS1", Value::Integer(new_row), None)?;
    file.redefine()
}

// ---- changes to files ----

/// Open a file at a table, and count its rows.
fn table(path: &str, hdu: usize) -> Result<(File, usize)> {
    let mut file = change(path, hdu, "for writing")?;
    if file.layout.hdutype == IMAGE_HDU {
        return Err(Error::Internal(format!("HDU {hdu} of {path} is not a table")));
    }
    let rows = tables::rows(&mut file).map_err(|fail| failed("Failed to get table row count", fail))?;
    Ok((file, rows.max(0) as usize))
}

/// What it means for the data that some rows make room for `new` ones. Only for a table without a heap is that easy to
/// tell.
fn moves(file: &File, first: usize, old: usize, new: usize) -> What {
    let layout = &file.layout;
    if layout.heapsize > 0 || file.is_cut_off || file.columns.iter().any(|column| column.tdatatype < 0) {
        return What::Anything;
    }
    let moves = || {
        let (start, row) = (
            u64::try_from(layout.datastart).ok()?,
            u64::try_from(layout.rowlength).ok()?,
        );
        let at = |rows: usize| row.checked_mul(rows as u64)?.checked_add(start);
        Some(Moves {
            old: at(first)?..at(first.checked_add(old)?)?,
            new: row.checked_mul(new as u64)?,
            end: at(usize::try_from(layout.numrows).ok()?)?,
        })
    };
    moves().map_or(What::Anything, What::Rows)
}

/// Write the checksums of a table that had some, and put the file in order.
fn finish_table(mut file: File, sums: Option<Sums>, threads: usize, what: &str) -> Result<()> {
    if let Some(sums) = sums {
        sums.after(&mut file, threads)?;
    }
    finish(file, what)
}

/// Add rows behind the last one. It is false, and nothing has changed, when the descriptors have to get longer first and
/// that is not allowed.
pub fn append(path: &str, hdu: usize, batch: Batch<'_>, way: Way) -> Result<bool> {
    let (file, first) = table(path, hdu)?;
    append_to(file, first, batch, way)
}

/// Add rows if every column gets the very numbers that the table stores. It is false, and nothing has changed, when
/// anything about them or about the table is left to decide.
pub fn append_plain(path: &str, hdu: usize, batch: Batch<'_>, threads: usize) -> Result<bool> {
    // `append` tells what is wrong with a table that cannot be changed.
    let Ok((file, first)) = table(path, hdu) else {
        return Ok(false);
    };
    let is_packed = file.find("ZTABLE", 0).is_some();
    if is_packed || file.layout.hdutype != BINARY_TBL || batch.rows == 0 || !fits(&file, &batch) {
        return Ok(false);
    }
    let way = Way {
        threads,
        most_heap: MOST_SHORT,
        may_widen: false,
    };
    append_to(file, first, batch, way)
}

/// Whether each column of a table gets numbers of the type that it stores.
fn fits(file: &File, batch: &Batch<'_>) -> bool {
    let given = &batch.columns;
    // They usually come in the order of the table.
    let of = |(index, name): (usize, String)| {
        let there = given.get(index).filter(|(other, _)| *other == name);
        there.or_else(|| given.iter().find(|(other, _)| *other == name))
    };
    let mut columns = names(&file.columns).into_iter().enumerate().map(of).zip(&file.columns);
    given.len() == file.columns.len()
        && columns.all(|(given, column)| given.is_some_and(|(_, numbers)| numbers.is_as_stored(column, batch.rows)))
}

fn append_to(mut file: File, first: usize, batch: Batch<'_>, way: Way) -> Result<bool> {
    let rows = Rows {
        first,
        count: batch.rows,
        are_new: true,
    };
    let moves = moves(&file, first, 0, batch.rows);
    let sums = Sums::before(&mut file, moves, way.threads)?;
    let is_done = write(&mut file, batch, rows, way, "append_rows")?;
    if is_done {
        finish_table(file, sums, way.threads, "appending rows")?;
    }
    Ok(is_done)
}

/// Insert rows before the one with the number `first`, counted from 0.
pub fn insert(path: &str, hdu: usize, first: usize, batch: Batch<'_>, way: Way) -> Result<bool> {
    if batch.rows == 0 {
        return Ok(true);
    }
    let (mut file, there) = table(path, hdu)?;
    if first > there {
        return Err(Error::Internal("insert_rows start_row out of range".into()));
    }
    let rows = Rows {
        first,
        count: batch.rows,
        are_new: true,
    };
    let moves = moves(&file, first, 0, batch.rows);
    let sums = Sums::before(&mut file, moves, way.threads)?;
    let is_done = write(&mut file, batch, rows, way, "insert_rows")?;
    if is_done {
        finish_table(file, sums, way.threads, "inserting rows")?;
    }
    Ok(is_done)
}

/// Give columns other values in rows that exist.
pub fn update(path: &str, hdu: usize, first: usize, batch: Batch<'_>, way: Way) -> Result<bool> {
    if batch.rows == 0 {
        return Ok(true);
    }
    let (mut file, there) = table(path, hdu)?;
    if first.checked_add(batch.rows).is_none_or(|end| end > there) {
        return Err(Error::Internal(format!(
            "update_rows goes beyond the last of {there} rows"
        )));
    }
    let rows = Rows {
        first,
        count: batch.rows,
        are_new: false,
    };
    let moves = moves(&file, first, batch.rows, batch.rows);
    let sums = Sums::before(&mut file, moves, way.threads)?;
    let is_done = write(&mut file, batch, rows, way, "update_rows")?;
    if is_done {
        finish_table(file, sums, way.threads, "updating rows")?;
    }
    Ok(is_done)
}

/// Delete up to so many rows from the one with the number `first` on, counted from 0.
pub fn delete(path: &str, hdu: usize, first: usize, count: usize, threads: usize) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let (mut file, there) = table(path, hdu)?;
    if first >= there {
        return Err(Error::Internal("delete_rows start_row out of range".into()));
    }
    let count = count.min(there - first);
    let moves = moves(&file, first, count, 0);
    let sums = Sums::before(&mut file, moves, threads)?;
    let done = tables::delete_rows(&mut file, first as i64 + 1, count as i64);
    done.map_err(|fail| failed("Failed to delete rows from FITS table", fail))?;
    finish_table(file, sums, threads, "deleting rows")
}

/// Give columns other names. All of them get theirs at once, so two can trade names.
pub fn rename(path: &str, hdu: usize, names_of: &HashMap<String, String>, threads: usize) -> Result<()> {
    let (mut file, _) = table(path, hdu)?;
    let sums = Sums::before(&mut file, What::Header, threads)?;
    let there = names(&file.columns);
    let mut new: BTreeMap<usize, &str> = BTreeMap::new();
    for (old, name) in names_of.iter().filter(|(old, name)| old != name) {
        let index = find(&file, &there, old);
        let index = index.ok_or_else(|| Error::Internal(format!("Column not found for rename_columns: {old}")))?;
        if new.insert(index, name).is_some() {
            return Err(Error::Internal(format!("Column renamed more than once: {old}")));
        }
    }
    let mut seen = BTreeSet::new();
    let all = file
        .columns
        .iter()
        .enumerate()
        .map(|(index, column)| match new.get(&index) {
            Some(name) => name.to_ascii_uppercase(),
            None => String::from_utf8_lossy(column.name()).to_ascii_uppercase(),
        });
    let all: Vec<_> = all.collect();
    // Two old names can be the same already. That is not for us to decide.
    for (index, name) in all.iter().enumerate() {
        let is_new = new.contains_key(&index)
            || all
                .iter()
                .zip(0..)
                .any(|(other, i)| other == name && new.contains_key(&i));
        if !seen.insert(name) && is_new {
            let name = new.get(&index).copied().unwrap_or(name);
            return Err(Error::Internal(format!("Target column already exists: {name}")));
        }
    }
    for (index, name) in new {
        file.header.next = 0;
        let key = format!("TTYPE{}", index + 1);
        let done = file.set_key(key.as_bytes(), Value::Text(name.as_bytes()), None);
        done.map_err(|fail| {
            failed(
                format_args!("Failed to update column name for column {}", index + 1),
                fail,
            )
        })?;
    }
    finish_table(file, sums, threads, "renaming columns")
}

/// Remove columns.
pub fn drop(path: &str, hdu: usize, columns: &[String], threads: usize) -> Result<()> {
    let (mut file, _) = table(path, hdu)?;
    let sums = Sums::before(&mut file, What::Anything, threads)?;
    let names = names(&file.columns);
    let mut indexes = BTreeSet::new();
    for name in columns {
        let index = find(&file, &names, name);
        indexes.insert(index.ok_or_else(|| Error::Internal(format!("Column not found for drop_columns: {name}")))?);
    }
    for index in indexes.into_iter().rev() {
        let done = tables::delete_column(&mut file, index as i32 + 1);
        done.map_err(|fail| failed("Failed to delete column", fail))?;
    }
    finish_table(file, sums, threads, "dropping columns")
}

/// A table that gets rows one batch after the other.
pub struct Stream {
    file: File,
    rows: usize,
}

impl Stream {
    pub fn open(path: &str, hdu: usize) -> Result<Stream> {
        let (file, rows) = table(path, hdu)?;
        Ok(Stream { file, rows })
    }

    /// So many rows does the table have.
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn row_bytes(&self) -> usize {
        self.file.layout.rowlength.max(0) as usize
    }

    pub fn append(&mut self, batch: Batch<'_>, way: Way) -> Result<()> {
        let rows = Rows {
            first: self.rows,
            count: batch.rows,
            are_new: true,
        };
        write(&mut self.file, batch, rows, way, "write_rows")?;
        self.rows += rows.count;
        Ok(())
    }

    /// Add rows as their bytes.
    pub fn append_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if !bytes.is_empty() {
            let done = tables::write_bytes(&mut self.file, self.rows as i64 + 1, 1, bytes);
            done.map_err(|fail| failed("Failed to write rows of a FITS table", fail))?;
            self.rows += bytes.len() / self.row_bytes();
        }
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        finish(self.file, "a table stream")
    }
}
