//! Many streams, of which some are always under way at the same time, on one core.

use super::flat::Flat;
use super::turns::{AT_ONCE, Lane, Turns};
use super::unpack::{Block, Stop, Stream, Unpack};
use super::{Trouble, Wrapper, header, trailer};
use crate::wide::{Work, with_wide_vectors};

/// A stream that is unpacked together with others.
pub struct Job<'a, T> {
    /// The stream, and maybe more behind it.
    pub packed: &'a [u8],
    /// Room for all that comes out. If [`SPARE`](super::SPARE) more bytes are there, the end takes no extra time.
    pub out: &'a mut [u8],
    /// What the one who gave it wants to know about it when it is done.
    pub label: T,
}

/// Where [`Unpacker::unpack_each`](super::Unpacker::unpack_each) gets its jobs, and where they go when they are done.
pub trait Jobs<'a> {
    type Label;

    /// The next one, or None when there are no more. No more than [`AT_ONCE`] jobs are out at the same time.
    fn next(&mut self) -> Option<Job<'a, Self::Label>>;

    /// Take a job back. The result is that of [`unpack`](super::unpack). They can come in any order.
    fn done(&mut self, job: Job<'a, Self::Label>, result: Result<(usize, usize), Trouble>);
}

/// A job that is under way.
struct Going<'a, T> {
    job: Job<'a, T>,
    /// Where DEFLATE begins, behind the header.
    start: usize,
    stream: Stream<'a>,
    /// The number of its block.
    which: usize,
}

pub fn unpack_each<'a, J: Jobs<'a>>(blocks: &mut [Block<Flat>; AT_ONCE], wrapper: Wrapper, jobs: &mut J) {
    let mut going = Vec::with_capacity(AT_ONCE);
    for (which, block) in blocks.iter_mut().enumerate() {
        going.extend(begin(block, which, wrapper, jobs));
    }
    while !going.is_empty() {
        let stopped = take_turns(blocks, &mut going);
        let which = going[stopped].which;
        let Some(result) = go_on(&mut going[stopped], &mut blocks[which], true) else {
            continue;
        };
        finish(going.swap_remove(stopped), wrapper, jobs, result);
        // The next one takes its place, so that three of them always have the blocks 0, 1 and 2.
        if let Some(next) = begin(&mut blocks[which], which, wrapper, jobs) {
            going.push(next);
            let last = going.len() - 1;
            going.swap(stopped, last);
        }
    }
}

/// Begin with the next job that has something to do for the loops. Those before it are done after that.
fn begin<'a, J: Jobs<'a>>(
    block: &mut Block<Flat>,
    which: usize,
    wrapper: Wrapper,
    jobs: &mut J,
) -> Option<Going<'a, J::Label>> {
    loop {
        let job = jobs.next()?;
        let start = match header(job.packed, wrapper) {
            Ok(start) => start,
            Err(trouble) => {
                jobs.done(job, Err(trouble));
                continue;
            }
        };
        let mut going = Going {
            start,
            stream: Stream::new(&job.packed[start..]),
            which,
            job,
        };
        match go_on(&mut going, block, false) {
            None => return Some(going),
            Some(result) => finish(going, wrapper, jobs, result),
        }
    }
}

/// Check what is behind a stream, and give its job back.
fn finish<'a, J: Jobs<'a>>(
    mut going: Going<'a, J::Label>,
    wrapper: Wrapper,
    jobs: &mut J,
    result: Result<(), Trouble>,
) {
    let (job, written) = (going.job, going.stream.written);
    let result = result.and_then(|()| {
        let end = going.start + going.stream.bits.finish_byte();
        Ok((
            end + trailer(&job.packed[end..], wrapper, &job.out[..written])?,
            written,
        ))
    });
    jobs.done(job, result);
}

/// Look at each symbol until the loops can go on, and at one at least if they have stopped there. Returns the result
/// if the stream ends before.
fn go_on<T>(going: &mut Going<T>, block: &mut Block<Flat>, have_stopped: bool) -> Option<Result<(), Trouble>> {
    let Going { stream, job, .. } = going;
    // SAFETY: this is all of `out`, and only this stream was with the block since it began.
    let unpack = unsafe { Unpack::new(stream, block, job.out.as_mut_ptr(), job.out.len()) };
    match with_wide_vectors(GoOn { unpack, have_stopped }) {
        Ok(true) => None,
        Ok(false) => Some(Ok(())),
        Err(stop) => Some(Err(stop.into())),
    }
}

struct GoOn<'r, 'a> {
    unpack: Unpack<'r, 'a, Flat>,
    have_stopped: bool,
}

impl Work for GoOn<'_, '_> {
    /// Whether the loops can go on. Otherwise the stream is done.
    type Result = Result<bool, Stop>;

    #[inline(always)]
    fn run(self) -> Self::Result {
        let GoOn {
            mut unpack,
            mut have_stopped,
        } = self;
        while unpack.begin_symbols()? {
            if !have_stopped && lane(unpack.stream, unpack.out, unpack.room).is_some() {
                return Ok(true);
            }
            have_stopped = false;
            if unpack.one_symbol()? {
                unpack.end_block();
            }
        }
        Ok(false)
    }
}

/// Where a stream is with symbols of a block, for the loops. None if one of its ends is too near.
#[inline(always)]
fn lane(stream: &Stream, out: *mut u8, room: usize) -> Option<Lane> {
    // SAFETY: no more bytes are written than there is room for.
    unsafe { Lane::new(stream.bits.stream, stream.bits.at(), out, room, stream.written) }
}

/// Go on with all of them in turns. Returns the first one that has to stop.
fn take_turns<T>(blocks: &[Block<Flat>; AT_ONCE], going: &mut [Going<T>]) -> usize {
    match going {
        [a] => in_turns(blocks, [a]),
        [a, b] => in_turns(blocks, [a, b]),
        [a, b, c] => in_turns(blocks, [a, b, c]),
        _ => unreachable!("there are {AT_ONCE} blocks"),
    }
}

fn in_turns<const K: usize, T>(blocks: &[Block<Flat>; AT_ONCE], mut going: [&mut Going<T>; K]) -> usize
where
    for<'r> Turns<'r, K>: Work<Result = usize>,
{
    let which = going.each_ref().map(|going| going.which);
    let lanes = going.each_mut().map(|going| {
        let out = &mut going.job.out;
        lane(&going.stream, out.as_mut_ptr(), out.len())
    });
    // One of the others can have come too near to an end just before the loops stopped.
    if let Some(stopped) = lanes.iter().position(Option::is_none) {
        return stopped;
    }
    let mut lanes = lanes.map(|lane| lane.expect("all of them are there"));
    // SAFETY: each lane is one of these streams, which are with the symbols of their blocks.
    let stopped = with_wide_vectors(unsafe { Turns::new(blocks, which, &mut lanes) });
    for (going, lane) in going.into_iter().zip(lanes) {
        let bits = &mut going.stream.bits;
        let (at, written) = lane.place(bits.stream);
        bits.go_to(at);
        going.stream.written = written;
    }
    stopped
}
