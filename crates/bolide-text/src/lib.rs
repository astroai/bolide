//! Columns of Arrow as text, with one line for each row: [`csv`] with any character between the values, and [`votable`]
//! for astronomers.
//!
//! Several threads make the lines while one writes those that are ready, because a file takes the bytes of one thread at
//! a time.
#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::mem;
use std::ops::Range;

use bolide_base::{Result, pool};

pub mod csv;
mod numbers;
#[cfg(feature = "python")]
pub mod python;
pub mod votable;

/// About so many bytes of text belong to one piece of work.
const PIECE: usize = 1 << 17;
/// So many bytes a value takes, more or less.
const GUESS: usize = 10;
/// So many pieces are made at a time, while the ones before them are written.
const PIECES: usize = 32;

/// Write a line for each row, on up to `threads` threads. `put` makes the one with this number behind what is there, and
/// a row has about so many `values`. After an error, some lines can be written already.
pub fn write_rows<W: Write + Send, E: Send + From<bolide_base::Error> + From<io::Error>>(
    to: &mut W,
    rows: usize,
    values: usize,
    threads: usize,
    put: impl Fn(&mut Vec<u8>, usize) -> Result<()> + Sync,
) -> Result<(), E> {
    enum Task<'t, W> {
        Write(&'t mut W, &'t [Vec<u8>]),
        Make(Range<usize>, &'t mut Vec<u8>),
    }
    let each = (PIECE / (values.max(1) * GUESS)).max(1);
    let count = rows.div_ceil(each).min(PIECES);
    let (mut ready, mut next) = (vec![Vec::new(); count], vec![Vec::new(); count]);
    let mut first = 0;
    while first < rows || ready.iter().any(|text| !text.is_empty()) {
        let mut tasks = vec![Task::Write(&mut *to, &ready)];
        for text in &mut next {
            let end = rows.min(first + each);
            tasks.push(Task::Make(first..end, text));
            first = end;
        }
        pool::run_each(tasks, threads, |task| match task {
            Task::Write(to, texts) => Ok(texts.iter().try_for_each(|text| to.write_all(text))?),
            Task::Make(rows, text) => {
                // Threads that count the bytes of texts next to each other in the list would hold each other up.
                let mut own = mem::take(text);
                own.clear();
                for row in rows {
                    put(&mut own, row)?;
                }
                *text = own;
                Ok::<_, E>(())
            }
        })?;
        mem::swap(&mut ready, &mut next);
    }
    Ok(())
}
