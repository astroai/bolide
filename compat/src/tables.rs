//! Creating tables, what is known about their columns, and rows and columns that come and go.

use std::ffi::c_int;

use crate::cards;
use crate::errors::{Done, Fail, fail, push};
use crate::file::{File, Insert};
use crate::formats::{
    self, Binary, TBIT, TBYTE, TCOMPLEX, TDBLCOMPLEX, TDOUBLE, TFLOAT, TLOGICAL, TLONG, TLONGLONG, TSBYTE, TSHORT,
    TSTRING, TULONG, TULONGLONG, TUSHORT,
};
use crate::header;
use crate::heap;
use crate::images;
use crate::keys::Value;
use crate::status;
use crate::structure::{ASCII_TBL, BINARY_TBL, Column, IMAGE_HDU, RECORD, whole_records};

const MOST_COLUMNS: usize = 999;
/// Bytes of rows that are moved at once.
const CHUNK: i64 = 1 << 18;

/// A column that is about to be made. Without a name or a unit, there is no card for it.
#[derive(Clone, Copy, Debug)]
pub struct New<'a> {
    pub name: &'a [u8],
    pub format: &'a [u8],
    pub unit: &'a [u8],
}

fn put(file: &mut File, name: &str, value: Value, comment: &str) -> Done {
    file.add_key(name.as_bytes(), value, Some(comment.as_bytes()))
}

/// Begin a new table at the end of the file (`ffcrtb`). The first HDU of a file is an image, so a file without any HDU
/// gets an empty one.
pub fn create(file: &mut File, kind: c_int, rows: i64, columns: &[New], name: &[u8]) -> Done {
    file.add_hdu()?;
    if file.current() == 0 {
        images::create(file, 16, &[])?;
        file.add_hdu()?;
    }
    let (kind, function) = match kind {
        ASCII_TBL => ("ASCII", "ffphtb"),
        BINARY_TBL => ("binary", "ffphbn"),
        _ => return Err(Fail(status::NOT_TABLE)),
    };
    if rows < 0 {
        return Err(Fail(status::NEG_ROWS));
    } else if columns.len() > MOST_COLUMNS {
        return Err(Fail(status::BAD_TFIELDS));
    }
    let work = |file: &mut File| {
        if kind == "ASCII" {
            begin_ascii(file, rows, columns)?;
        } else {
            begin_binary(file, rows, columns)?;
        }
        if !name.is_empty() {
            let comment = format!("name of this {kind} table extension");
            put(file, "EXTNAME", Value::Text(name), &comment)?;
        }
        Ok(())
    };
    work(file).inspect_err(|_| push(format!("Failed to write {kind} table header keywords ({function})")))
}

/// The header of a binary table (`ffphbn`).
fn begin_binary(file: &mut File, rows: i64, columns: &[New]) -> Done {
    let count = columns.len() as i64;
    put(file, "XTENSION", Value::Text(b"BINTABLE"), "binary table extension")?;
    put(file, "BITPIX", Value::Integer(8), "8-bit bytes")?;
    put(file, "NAXIS", Value::Integer(2), "2-dimensional binary table")?;
    let mut width: i64 = 0;
    for column in columns {
        width = width.saturating_add(bytes(column.format)?);
    }
    put(file, "NAXIS1", Value::Integer(width), "width of table in bytes")?;
    put(file, "NAXIS2", Value::Integer(rows), "number of rows in table")?;
    put(file, "PCOUNT", Value::Integer(0), "size of special data area")?;
    put(file, "GCOUNT", Value::Integer(1), "one data group (required keyword)")?;
    put(file, "TFIELDS", Value::Integer(count), "number of fields in each row")?;
    for (number, column) in (1..).zip(columns) {
        put_name(file, number, column.name)?;
        check_length(column.format, "BIN", "ffphbn")?;
        put_format(file, number, column.format, &describe(column.format)?)?;
        put_unit(file, number, column.unit)?;
    }
    Ok(())
}

/// The header of an ASCII table, with a blank between its columns (`ffphtb`).
fn begin_ascii(file: &mut File, rows: i64, columns: &[New]) -> Done {
    let count = columns.len() as i64;
    let mut starts = Vec::new();
    let mut width: i64 = 0;
    for column in columns {
        starts.push(width.saturating_add(1));
        width = width.saturating_add(formats::ascii(column.format)?.width + 1);
    }
    width = (width - 1).max(0);
    put(file, "XTENSION", Value::Text(b"TABLE"), "ASCII table extension")?;
    put(file, "BITPIX", Value::Integer(8), "8-bit ASCII characters")?;
    put(file, "NAXIS", Value::Integer(2), "2-dimensional ASCII table")?;
    put(file, "NAXIS1", Value::Integer(width), "width of table in characters")?;
    put(file, "NAXIS2", Value::Integer(rows), "number of rows in table")?;
    put(
        file,
        "PCOUNT",
        Value::Integer(0),
        "no group parameters (required keyword)",
    )?;
    put(file, "GCOUNT", Value::Integer(1), "one data group (required keyword)")?;
    put(file, "TFIELDS", Value::Integer(count), "number of fields in each row")?;
    for ((number, column), start) in (1..).zip(columns).zip(starts) {
        put_name(file, number, column.name)?;
        if start > width {
            return Err(Fail(status::BAD_TBCOL));
        }
        let comment = format!("beginning column of field {number:3}");
        put(file, &format!("TBCOL{number}"), Value::Integer(start), &comment)?;
        check_length(column.format, "ASCII", "ffphtb")?;
        let format = column.format.to_ascii_uppercase();
        let comment = "Fortran-77 format of field";
        put(file, &format!("TFORM{number}"), Value::Text(&format), comment)?;
        put_unit(file, number, column.unit)?;
    }
    Ok(())
}

fn put_name(file: &mut File, number: usize, name: &[u8]) -> Done {
    if name.is_empty() {
        return Ok(());
    }
    let comment = format!("label for field {number:3}");
    put(file, &format!("TTYPE{number}"), Value::Text(name), &comment)
}

fn put_unit(file: &mut File, number: usize, unit: &[u8]) -> Done {
    if unit.is_empty() {
        return Ok(());
    }
    let comment = "physical unit of field";
    put(file, &format!("TUNIT{number}"), Value::Text(unit), comment)
}

fn check_length(format: &[u8], kind: &str, function: &str) -> Done {
    if format.len() > 29 {
        let message = format!("Error: {kind} table TFORM code is too long ({function})");
        return fail(status::BAD_TFORM, message);
    }
    Ok(())
}

/// Bytes that a column of a binary table takes in a row.
fn bytes(format: &[u8]) -> Done<i64> {
    let Binary { code, repeat, .. } = formats::binary(format)?;
    Ok(match code {
        ..=0 if format.to_ascii_uppercase().contains(&b'Q') => 16,
        ..=0 => 8,
        TBIT => repeat.saturating_add(7) / 8,
        TSTRING => repeat,
        _ => repeat.saturating_mul((code / 10).into()),
    })
}

/// The comment of TFORM in a binary table.
fn describe(format: &[u8]) -> Done<String> {
    let Binary { code, repeat, .. } = formats::binary(format)?;
    let what = match code {
        TSTRING => {
            // Somebody may have taken A8 for 8A. This is no error, but it is worth a remark.
            let after = format.iter().position(|c| c.eq_ignore_ascii_case(&b'A'));
            let (_, width, _) = cards::leading_integer(&format[after.map_or(0, |at| at + 1)..]);
            match width {
                Some(width) if width as i64 > repeat && repeat == 1 => {
                    return Ok("ERROR??  USING ASCII TABLE SYNTAX BY MISTAKE??".into());
                }
                Some(width) if width as i64 > repeat => {
                    return Ok("rAw FORMAT ERROR! UNIT WIDTH w > COLUMN WIDTH r".into());
                }
                _ => "ASCII Character",
            }
        }
        TBIT => "BIT",
        TBYTE => "BYTE",
        TLOGICAL => "1-byte LOGICAL",
        TSHORT | TUSHORT => "2-byte INTEGER",
        TLONG | TULONG => "4-byte INTEGER",
        TLONGLONG | TULONGLONG => "8-byte INTEGER",
        TFLOAT => "4-byte REAL",
        TDOUBLE => "8-byte DOUBLE",
        TCOMPLEX => "COMPLEX",
        TDBLCOMPLEX => "DOUBLE COMPLEX",
        TSBYTE => return Ok("data format of field".into()),
        _ => "variable length array",
    };
    Ok(format!("data format of field: {what}"))
}

/// Write TFORM of a binary table. FITS has no letters S, U, V and W. It stores these numbers as those of another type,
/// minus an offset.
fn put_format(file: &mut File, number: usize, format: &[u8], comment: &str) -> Done {
    let mut format = format.to_ascii_uppercase();
    let integers = "offset for unsigned integers";
    let offset = match formats::binary(&format)?.code.abs() {
        TSBYTE => Some((b'S', b'B', Value::Integer(-128), "offset for signed bytes")),
        TUSHORT => Some((b'U', b'I', Value::Integer(1 << 15), integers)),
        TULONG => Some((b'V', b'J', Value::Integer(1 << 31), integers)),
        TULONGLONG => Some((b'W', b'K', Value::Unsigned(1 << 63), integers)),
        _ => None,
    };
    if let Some((letter, stored, ..)) = offset
        && let Some(found) = format.iter_mut().find(|c| **c == letter)
    {
        *found = stored;
    }
    put(file, &format!("TFORM{number}"), Value::Text(&format), comment)?;
    if let Some((.., zero, what)) = offset {
        put(file, &format!("TZERO{number}"), zero, what)?;
        let comment = "data are not scaled";
        put(file, &format!("TSCAL{number}"), Value::Integer(1), comment)?;
    }
    Ok(())
}

// ---- columns ----

/// The column with this number, counted from 1.
pub fn column(file: &mut File, number: c_int) -> Done<&mut Column> {
    file.define()?;
    let index = usize::try_from(number).ok().and_then(|number| number.checked_sub(1));
    let column = index.and_then(|index| file.columns.get_mut(index));
    column.ok_or(Fail(status::BAD_COL_NUM))
}

/// What a column holds (`ffgtclll`).
pub fn format(file: &mut File, number: c_int) -> Done<Binary> {
    let is_ascii = file.layout.hdutype == ASCII_TBL;
    let column = column(file, number)?;
    if is_ascii {
        let format = formats::ascii(column.format())?;
        return Ok(Binary {
            code: format.code,
            repeat: 1,
            width: format.width,
        });
    }
    Ok(Binary {
        code: column.tdatatype,
        repeat: column.trepeat,
        width: column.twidth,
    })
}

/// The same, but with the smallest type that can hold the numbers when they are scaled (`ffeqtyll`).
pub fn scaled_format(file: &mut File, number: c_int) -> Done<Binary> {
    let mut format = format(file, number)?;
    let column = column(file, number)?;
    let (scale, zero) = (column.tscale, column.tzero);
    let (lowest, highest) = match format.code.abs() {
        _ if scale == 1.0 && zero == 0.0 => return Ok(format),
        TBYTE => (0.0, 255.0),
        TSHORT => (-32768.0, 32767.0),
        TLONG => (-2147483648.0, 2147483647.0),
        TLONGLONG => (-9223372036854775808.0, 9223372036854775807.0),
        _ => return Ok(format),
    };
    let ends = (zero + scale * lowest, zero + scale * highest);
    let (lowest, highest) = if scale >= 0.0 { ends } else { (ends.1, ends.0) };
    let is_whole = |number: f64| number as i64 as f64 == number;
    let has_offset = zero == 2147483648.0 || zero == 9223372036854775808.0;
    let code = if !has_offset && !(zero < 2147483648.0 && is_whole(zero) && is_whole(scale)) {
        match format.code.abs() {
            TBYTE | TSHORT => TFLOAT,
            _ => TDOUBLE,
        }
    } else if lowest == -128.0 && highest == 127.0 {
        TSBYTE
    } else if lowest >= -32768.0 && highest <= 32767.0 {
        TSHORT
    } else if lowest >= 0.0 && highest <= 65535.0 {
        TUSHORT
    } else if lowest >= -2147483648.0 && highest <= 2147483647.0 {
        TLONG
    } else if lowest >= 0.0 && highest < 4294967296.0 {
        TULONG
    } else if lowest >= -9223372036854775808.0 && highest <= 9223372036854775807.0 {
        TLONGLONG
    } else if lowest >= 0.0 && highest <= 18446744073709551616.0 {
        TULONGLONG
    } else {
        TDOUBLE
    };
    format.code = if format.code < 0 { -code } else { code };
    Ok(format)
}

/// Say what the numbers in a column mean, whatever its TSCAL and TZERO are (`fftscl`). The next change to the header
/// forgets that.
pub fn set_scale(file: &mut File, number: c_int, scale: f64, zero: f64) -> Done {
    if scale == 0.0 {
        return Err(Fail(status::ZERO_SCALE));
    } else if file.kind()? == IMAGE_HDU {
        return Err(Fail(status::NOT_TABLE));
    }
    let column = column(file, number)?;
    (column.tscale, column.tzero) = (scale, zero);
    Ok(())
}

// ---- rows ----

/// The number of rows (`ffgnrw`).
pub fn rows(file: &mut File) -> Done<i64> {
    file.define()?;
    if file.layout.hdutype == IMAGE_HDU {
        return Err(Fail(status::NOT_TABLE));
    }
    Ok(file.layout.numrows)
}

/// Where bytes of some rows are, and which row the last of them belongs to. The numbers of the first row and of its
/// first byte are counted from 1.
fn place(file: &File, row: i64, first: i64, count: usize) -> Done<(u64, i64)> {
    if row < 1 {
        return Err(Fail(status::BAD_ROW_NUM));
    } else if first < 1 {
        return Err(Fail(status::BAD_ELEM_NUM));
    }
    let layout = &file.layout;
    let place = || {
        let last = (first - 1).checked_add(count as i64 - 1)?;
        let last_row = last.checked_div(layout.rowlength)?.checked_add(row)?;
        let at = layout.rowlength.checked_mul(row - 1)?.checked_add(first - 1)?;
        let at = at.checked_add(layout.datastart)?;
        Some((u64::try_from(at).ok()?, last_row))
    };
    place().ok_or(Fail(status::BAD_ROW_NUM))
}

/// Read bytes of rows as they are (`ffgtbb`).
pub fn read_bytes(file: &mut File, row: i64, first: i64, out: &mut [u8]) -> Done {
    if out.is_empty() {
        return Ok(());
    }
    file.define()?;
    let (at, last_row) = place(file, row, first, out.len())?;
    if last_row > file.layout.numrows {
        return fail(status::BAD_ROW_NUM, "attempt to read past end of table (ffgtbb)");
    }
    file.read_at(at, out)
}

/// Write bytes of rows as they are (`ffptbb`). The table gets longer when they are behind its end.
pub fn write_bytes(file: &mut File, row: i64, first: i64, bytes: &[u8]) -> Done {
    if bytes.is_empty() {
        return Ok(());
    }
    file.define()?;
    let (at, last_row) = place(file, row, first, bytes.len())?;
    grow(file, last_row)?;
    file.write_at(at, bytes)
}

/// Give a table at least so many rows, because something is about to be written into the last of them.
pub fn grow(file: &mut File, rows: i64) -> Done {
    let layout = &mut file.layout;
    let more = rows.saturating_sub(layout.numrows);
    if more <= 0 {
        return Ok(());
    }
    if file.is_last && layout.heapsize == 0 {
        // Nothing is in the way. The file gets longer when the rows are written.
        let bytes = more.checked_mul(layout.rowlength).ok_or(Fail(status::BAD_ROW_NUM))?;
        layout.numrows = rows;
        move_heap(file, bytes);
        return Ok(());
    }
    let last = layout.numrows;
    insert_rows(file, last, more).inspect_err(|_| push(format!("Failed to add space for {more} new rows in table.")))
}

/// Insert rows behind the row number `after` (`ffirow`). Their bytes are 0, or blank in an ASCII table.
pub fn insert_rows(file: &mut File, after: i64, count: i64) -> Done {
    file.define()?;
    let layout = &file.layout;
    let (row, rows) = (layout.rowlength, layout.numrows);
    if layout.hdutype == IMAGE_HDU {
        let message = "Can only add rows to TABLE or BINTABLE extension (ffirow)";
        return fail(status::NOT_TABLE, message);
    } else if count < 0 {
        return Err(Fail(status::NEG_BYTES));
    } else if count == 0 {
        return Ok(());
    } else if after > rows {
        let message = "Insert position greater than the number of rows in the table (ffirow)";
        return fail(status::BAD_ROW_NUM, message);
    } else if after < 0 {
        return fail(status::BAD_ROW_NUM, "Insert position is less than 0 (ffirow)");
    }
    let new_rows = rows.checked_add(count).ok_or(Fail(status::BAD_ROW_NUM))?;
    check(file)?;
    let (at, bytes) = (row * after, row.checked_mul(count).ok_or(Fail(status::BAD_ROW_NUM))?);
    make_room(file, bytes)?;
    if bytes > 0 {
        let layout = &file.layout;
        let end = layout.heapstart.saturating_add(layout.heapsize);
        file.shift(layout.datastart.saturating_add(at), end.saturating_sub(at), bytes)?;
    }
    move_heap(file, bytes);
    set_rows(file, new_rows)?;
    file.layout.origrows += count;
    Ok(())
}

/// Delete rows, of which the first one has the number `first`, and what they had in the heap (`ffdrow`).
pub fn delete_rows(file: &mut File, first: i64, count: i64) -> Done {
    file.define()?;
    let layout = &file.layout;
    let (row, rows) = (layout.rowlength, layout.numrows);
    if layout.hdutype == IMAGE_HDU {
        let message = "Can only delete rows in TABLE or BINTABLE extension (ffdrow)";
        return fail(status::NOT_TABLE, message);
    } else if count < 0 {
        return Err(Fail(status::NEG_BYTES));
    } else if count == 0 {
        return Ok(());
    } else if first > rows {
        let message = "Delete position greater than the number of rows in the table (ffdrow)";
        return fail(status::BAD_ROW_NUM, message);
    } else if first < 1 {
        return fail(status::BAD_ROW_NUM, "Delete position is less than 1 (ffdrow)");
    } else if count > rows - first + 1 {
        let message = "No. of rows to delete exceeds size of table (ffdrow)";
        return fail(status::BAD_ROW_NUM, message);
    }
    // When the header has no value for it, the rows have no bytes, but they cannot go away.
    file.header.integer(b"NAXIS1")?;
    check(file)?;
    let (at, bytes) = (row * (first + count - 1), row * count);
    let layout = &file.layout;
    let end = layout.heapstart.saturating_add(layout.heapsize);
    file.shift(layout.datastart.saturating_add(at), end.saturating_sub(at), -bytes)?;
    file.remove_blocks((whole_records(end) - end).saturating_add(bytes) / RECORD)?;
    move_heap(file, -bytes);
    set_rows(file, rows - count)?;
    file.layout.origrows -= count;
    heap::compact(file)
}

/// Nothing moves in a table of which a part is missing in the file, or whose heap does not come behind its rows.
fn check(file: &mut File) -> Done {
    if file.is_cut_off {
        return fail(status::END_OF_FILE, "the file ends before the end of this table");
    }
    check_heap(file)?;
    // Nobody may have written the last rows of a new table yet. Then the file is still shorter.
    file.fill_up()
}

/// Make sure that the heap comes behind the rows, and that both can be counted in bytes.
pub fn check_heap(file: &File) -> Done {
    let layout = &file.layout;
    let rows = layout.rowlength.checked_mul(layout.numrows);
    if rows.is_none_or(|rows| rows > layout.heapstart) || layout.heapstart.checked_add(layout.datastart).is_none() {
        return fail(status::BAD_HEAP_PTR, "the heap of this table starts within its rows");
    }
    Ok(())
}

/// Make room for so many more bytes in the data.
fn make_room(file: &mut File, bytes: i64) -> Done {
    let layout = &file.layout;
    let end = layout.heapstart.saturating_add(layout.heapsize);
    let missing = bytes.saturating_sub(whole_records(end) - end);
    file.insert_blocks(whole_records(missing.max(0)) / RECORD, Insert::Data)
}

/// The heap starts so many bytes further back now. THEAP says that too, if it is there.
fn move_heap(file: &mut File, bytes: i64) {
    let start = file.layout.heapstart.saturating_add(bytes);
    file.layout.heapstart = start;
    let _ = file.change_key(b"THEAP", Value::Integer(start), None);
}

fn set_rows(file: &mut File, rows: i64) -> Done {
    file.layout.numrows = rows;
    file.change_key(b"NAXIS2", Value::Integer(rows), None)
}

// ---- columns that come and go ----

/// Insert a column before the one with the number `number`, or behind the last one if there is none (`fficol`).
pub fn insert_column(file: &mut File, number: c_int, name: &[u8], format: &[u8]) -> Done {
    file.define()?;
    let is_ascii = file.layout.hdutype == ASCII_TBL;
    if file.layout.hdutype == IMAGE_HDU {
        let message = "Can only add columns to TABLE or BINTABLE extension (fficls)";
        return fail(status::NOT_TABLE, message);
    } else if number < 1 {
        return Err(Fail(status::BAD_COL_NUM));
    } else if format.len() > cards::LONGEST_VALUE {
        return fail(status::BAD_TFORM, "Column format string too long (fficls)");
    }
    check(file)?;
    let count = file.columns.len();
    if count >= MOST_COLUMNS {
        return Err(Fail(status::BAD_TFIELDS));
    }
    let index = (number as usize - 1).min(count);
    let format = format.to_ascii_uppercase();
    let width = if is_ascii {
        formats::ascii(&format)?.width + 1
    } else {
        bytes(&format)?
    };
    let layout = &file.layout;
    let row = layout.rowlength;
    let at = file.columns.get(index).map_or(row, |column| column.tbcol);
    if !(0..=row).contains(&at) {
        return Err(Fail(status::BAD_TBCOL));
    }
    let new_row = row.checked_add(width);
    let end = new_row.and_then(|row| row.checked_mul(layout.numrows)?.checked_add(layout.datastart));
    let (Some(new_row), Some(_)) = (new_row, end) else {
        return Err(Fail(status::BAD_ROW_WIDTH));
    };
    let bytes = width * layout.numrows;

    make_room(file, bytes)?;
    let layout = &file.layout;
    if layout.heapsize > 0 {
        let heap = layout.datastart.saturating_add(layout.heapstart);
        file.shift(heap, layout.heapsize, bytes)?;
    }
    move_heap(file, bytes);
    widen_rows(file, at, width)?;

    move_starts(file, at, width)?;
    file.change_key(b"TFIELDS", Value::Integer(count as i64 + 1), None)?;
    file.change_key(b"NAXIS1", Value::Integer(new_row), None)?;
    if index < count {
        renumber(file, index + 1, count, 1)?;
    }
    let number = index + 1;
    put(file, &format!("TTYPE{number}"), Value::Text(name), "label for field")?;
    let comment = "format of field";
    if is_ascii {
        put(file, &format!("TFORM{number}"), Value::Text(&format), comment)?;
        // A blank comes between the columns: behind the new one, or before it when it is the last.
        let start = if index == count { at + 2 } else { at + 1 };
        let comment = "beginning column of field";
        put(file, &format!("TBCOL{number}"), Value::Integer(start), comment)?;
    } else {
        put_format(file, number, &format, comment)?;
    }
    file.redefine()
}

/// Delete a column (`ffdcol`). What it has in the heap stays there.
pub fn delete_column(file: &mut File, number: c_int) -> Done {
    file.define()?;
    if file.layout.hdutype == IMAGE_HDU {
        let message = "Can only delete column from TABLE or BINTABLE extension (ffdcol)";
        return fail(status::NOT_TABLE, message);
    }
    let (mut at, mut width) = {
        let column = column(file, number)?;
        (column.tbcol, column.twidth)
    };
    check(file)?;
    let (index, count) = (number as usize - 1, file.columns.len());
    let layout = &file.layout;
    let next = file.columns.get(index + 1);
    if layout.hdutype != ASCII_TBL {
        width = next.map_or(layout.rowlength, |next| next.tbcol) - at;
    } else if let Some(next) = next {
        // The blank between two columns goes away with the first of them, or with the last one of the table.
        width += i64::from(next.tbcol.saturating_sub(at) > width);
    } else if let Some(last) = index.checked_sub(1).map(|index| &file.columns[index])
        && at.saturating_sub(last.tbcol) > last.twidth
    {
        (at, width) = (at - 1, width + 1);
    }
    if at < 0 || at.saturating_add(width) > layout.rowlength {
        return Err(Fail(status::BAD_ROW_WIDTH));
    }
    let bytes = width * layout.numrows;
    let end = layout.heapstart.saturating_add(layout.heapsize);
    let blocks = (whole_records(end) - end).saturating_add(bytes) / RECORD;
    let row = layout.rowlength - width;

    narrow_rows(file, at, width)?;
    let layout = &file.layout;
    if layout.heapsize > 0 {
        let heap = layout.datastart.saturating_add(layout.heapstart);
        file.shift(heap, layout.heapsize, -bytes)?;
    }
    file.remove_blocks(blocks)?;
    move_heap(file, -bytes);
    move_starts(file, at, -width)?;
    file.change_key(b"TFIELDS", Value::Integer(count as i64 - 1), None)?;
    file.change_key(b"NAXIS1", Value::Integer(row), None)?;
    renumber(file, index + 1, count, -1)?;
    file.redefine()
}

/// Insert `width` bytes into every row, `at` bytes behind its start (`ffcins`).
fn widen_rows(file: &mut File, at: i64, width: i64) -> Done {
    let (start, row, rows) = (file.layout.datastart, file.layout.rowlength, file.layout.numrows);
    let new = row + width;
    let fill = file.fill();
    if width == 0 {
        return Ok(());
    }
    // The last rows first, so that none is overwritten before it was read.
    let at_once = CHUNK / new;
    let mut left = rows;
    if at_once == 0 {
        while left > 0 {
            left -= 1;
            let (from, to) = (start + left * row, start + left * new);
            file.move_bytes(from + at, row - at, to - from + width)?;
            file.move_bytes(from, at, to - from)?;
            file.put_fill(to + at, width, fill)?;
        }
        return Ok(());
    }
    let (before, new_size) = (at as usize, new as usize);
    let mut old_rows = Vec::new();
    let mut new_rows = Vec::new();
    while left > 0 {
        let count = left.min(at_once);
        left -= count;
        old_rows.resize((count * row) as usize, 0);
        new_rows.resize((count * new) as usize, 0);
        file.read_at((start + left * row) as u64, &mut old_rows)?;
        for (index, out) in new_rows.chunks_exact_mut(new_size).enumerate() {
            let (head, tail) = old_rows[index * row as usize..][..row as usize].split_at(before);
            out[..before].copy_from_slice(head);
            out[before..new_size - tail.len()].fill(fill);
            out[new_size - tail.len()..].copy_from_slice(tail);
        }
        file.write_at((start + left * new) as u64, &new_rows)?;
    }
    Ok(())
}

/// Remove `width` bytes from every row, `at` bytes behind its start (`ffcdel`).
fn narrow_rows(file: &mut File, at: i64, width: i64) -> Done {
    let (start, row, rows) = (file.layout.datastart, file.layout.rowlength, file.layout.numrows);
    let new = row - width;
    if width == 0 {
        return Ok(());
    }
    let at_once = CHUNK / row;
    let mut done = 0;
    if at_once == 0 {
        while done < rows {
            let (from, to) = (start + done * row, start + done * new);
            file.move_bytes(from, at, to - from)?;
            file.move_bytes(from + at + width, new - at, to - from - width)?;
            done += 1;
        }
        return Ok(());
    }
    let mut chunk = Vec::new();
    while done < rows {
        let count = (rows - done).min(at_once);
        chunk.resize((count * row) as usize, 0);
        file.read_at((start + done * row) as u64, &mut chunk)?;
        for index in 0..count {
            let (from, to) = ((index * row) as usize, (index * new) as usize);
            let (at, width, row) = (at as usize, width as usize, row as usize);
            chunk.copy_within(from..from + at, to);
            chunk.copy_within(from + at + width..from + row, to + at);
        }
        file.write_at((start + done * new) as u64, &chunk[..(count * new) as usize])?;
        done += count;
    }
    Ok(())
}

/// Columns of an ASCII table that start behind `at` start so many bytes further back now.
fn move_starts(file: &mut File, at: i64, bytes: i64) -> Done {
    if file.layout.hdutype != ASCII_TBL {
        return Ok(());
    }
    for number in 1..=file.columns.len() {
        let name = format!("TBCOL{number}").into_bytes();
        let start = file.header.integer(&name)?;
        if start > at {
            file.change_key(&name, Value::Integer(start.saturating_add(bytes)), None)?;
        }
    }
    Ok(())
}

/// Keywords that belong to a column and end with its number.
const NUMBERED: [&[u8]; 19] = [
    b"TBCOL", b"TFORM", b"TTYPE", b"TSCAL", b"TUNIT", b"TNULL", b"TZERO", b"TDISP", b"TLMIN", b"TLMAX", b"TDMIN",
    b"TDMAX", b"TCTYP", b"TCRPX", b"TCRVL", b"TCDLT", b"TCROT", b"TCUNI", b"TDIM",
];

/// Add `by` to the numbers in keywords of columns, from the number `first` to `last` (`ffkshf`). If that is less than
/// 0, the keywords with the number `first` go away.
fn renumber(file: &mut File, first: usize, last: usize, by: i64) -> Done {
    // The first 8 cards are those that every table begins with.
    let mut at = 8;
    while let Some(card) = file.cards().get(at) {
        let name = header::name(card);
        let root = NUMBERED.iter().find(|root| name.starts_with(root));
        let number = root.and_then(|root| cards::whole_long(&name[root.len()..name.len().min(8)]).ok());
        let (Some(root), Some(number)) = (root, number) else {
            at += 1;
            continue;
        };
        if by < 0 && number == first as i64 {
            file.remove(at)?;
            continue;
        }
        if (first as i64..=last as i64).contains(&number) {
            let mut card = *card;
            let name = [root, (number + by).to_string().as_bytes()].concat();
            card[..8].fill(b' ');
            card[..name.len()].copy_from_slice(&name);
            file.replace(at, &card)?;
        }
        at += 1;
    }
    Ok(())
}
