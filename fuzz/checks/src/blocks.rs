//! DEFLATE and BZIP2: what was packed comes back, and any bytes give the same bytes or the same error in every way that
//! there is to unpack them, and with the libraries of others.

use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;

use bolide_pack::bzip2 as packed_bzip2;
use bolide_pack::deflate::{self, Job, Jobs, Packer, Parts, Trouble, Unpacker, Wrapper};
use flate2::{Compression, Decompress, FlushDecompress, Status};

use crate::Choices;

/// Change some bytes, or cut the end off, or add something behind it.
pub fn damage(choices: &mut Choices, bytes: &mut Vec<u8>) {
    for _ in 0..choices.below(4) {
        let at = choices.below(bytes.len() + 1);
        match choices.below(8) {
            0 => bytes.truncate(at),
            1 => bytes.extend(choices.bytes(9)),
            2 => bytes.extend_from_within(at..),
            // The first bytes decide the most.
            3 => _ = bytes.get_mut(at % 32).map(|byte| *byte = choices.byte()),
            _ => _ = bytes.get_mut(at).map(|byte| *byte ^= choices.byte()),
        }
    }
}

/// What another library makes of a stream: all bytes that come out, and how many go in when it is right.
fn inflate(stream: &[u8], wrapper: Wrapper, room: usize) -> (Vec<u8>, Result<usize, Trouble>) {
    let mut inflate = match wrapper {
        Wrapper::None => Decompress::new(false),
        Wrapper::Zlib => Decompress::new(true),
        Wrapper::Gzip => Decompress::new_gzip(15),
    };
    let mut out = vec![0; room + 1];
    let result = loop {
        let before = (inflate.total_in() as usize, inflate.total_out() as usize);
        let status = inflate.decompress(&stream[before.0..], &mut out[before.1..], FlushDecompress::None);
        let after = (inflate.total_in() as usize, inflate.total_out() as usize);
        match status {
            _ if after.1 > room => break Err(Trouble::TooLong),
            Ok(Status::StreamEnd) => break Ok(after.0),
            Ok(_) if after == before => break Err(Trouble::Cut),
            Ok(_) => {}
            Err(_) => break Err(Trouble::Invalid),
        }
    };
    out.truncate(inflate.total_out() as usize);
    (out, result)
}

/// Some bytes that a packer can make smaller: the ones that are there, more than once.
pub fn content(choices: &mut Choices) -> Vec<u8> {
    let (times, step) = (choices.pick(&[1, 1, 2, 40, 300]), choices.byte());
    let some = choices.rest();
    (0..times)
        .flat_map(|i| {
            some.iter()
                .map(move |&byte| byte.wrapping_add((i as u8).wrapping_mul(step)))
        })
        .collect()
}

/// A stream of DEFLATE: any bytes, or something that was packed and then damaged.
fn stream(choices: &mut Choices, wrapper: Wrapper) -> Vec<u8> {
    match choices.below(4) {
        0 => {
            let start: &[u8] = match wrapper {
                Wrapper::None => &[],
                Wrapper::Zlib => &[0x78, 0x9c],
                Wrapper::Gzip => &[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3],
            };
            [start, choices.rest()].concat()
        }
        1 => {
            let mut damages = Choices::new(choices.bytes(16));
            let bytes = content(choices);
            let mut out = vec![0; Packer::most(bytes.len())];
            let size = Packer::default()
                .pack(&bytes, wrapper, &mut out)
                .expect("there is room");
            out.truncate(size);
            let (again, read) = inflate(&out, wrapper, bytes.len());
            assert!(
                again == bytes && read == Ok(size),
                "what we have packed is not what others unpack: {read:?}"
            );
            damage(&mut damages, &mut out);
            out
        }
        _ => {
            let level = Compression::new(choices.below(10) as u32);
            let mut damages = Choices::new(choices.bytes(16));
            let bytes = content(choices);
            let mut out = Vec::new();
            match wrapper {
                Wrapper::None => _ = flate2::read::DeflateEncoder::new(&bytes[..], level).read_to_end(&mut out),
                Wrapper::Zlib => _ = flate2::read::ZlibEncoder::new(&bytes[..], level).read_to_end(&mut out),
                Wrapper::Gzip => _ = flate2::read::GzEncoder::new(&bytes[..], level).read_to_end(&mut out),
            }
            damage(&mut damages, &mut out);
            out
        }
    }
}

const WRAPPERS: [Wrapper; 3] = [Wrapper::None, Wrapper::Zlib, Wrapper::Gzip];

/// See that a result is the one of the other library.
fn compare(
    how: &str,
    unpacked: Result<(usize, usize), Trouble>,
    out: &[u8],
    (bytes, result): &(Vec<u8>, Result<usize, Trouble>),
) {
    match *result {
        Ok(size) => {
            assert_eq!(unpacked, Ok((size, bytes.len())), "{how}");
            assert!(out[..bytes.len()] == *bytes, "{how}");
        }
        // Where a stream is also too long, nobody has to find the same first.
        Err(Trouble::TooLong) => assert!(unpacked.is_err(), "{how}"),
        Err(trouble) => assert_eq!(unpacked, Err(trouble), "{how}"),
    }
}

/// DEFLATE, one stream in every way.
pub fn deflate(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let wrapper = choices.pick(&WRAPPERS);
    let room = choices.pick(&[1 << 16, 0, 1, 100, 4000, 1 << 16]) + choices.below(256);
    let (width, mostly_literals, size) = (4 + choices.below(8), choices.yes(), 1 + choices.below(3000));
    let stream = stream(choices, wrapper);
    let expected = inflate(&stream, wrapper, room);
    // Each time in a room of its own, so that a sanitizer sees when somebody leaves it.
    let mut out = vec![0; room];
    compare("alone", deflate::unpack(&stream, wrapper, &mut out), &out, &expected);
    let mut out = vec![0; room];
    let unpacked = deflate::unpack_with_tables(&stream, wrapper, &mut out, width, mostly_literals);
    compare("with chosen tables", unpacked, &out, &expected);

    let mut more = b"before".to_vec();
    let read = deflate::unpack_more(&stream, wrapper, room, &mut more);
    match expected.1 {
        Err(Trouble::TooLong) => assert!(read.is_err()),
        result => assert_eq!(read, result),
    }
    assert!(more.starts_with(b"before") && more.len() <= 6 + room);
    // Files that are cut can be read as far as they go.
    assert!(matches!(read, Err(Trouble::Invalid | Trouble::TooLong)) || more[6..] == expected.0);

    if wrapper == Wrapper::Gzip {
        let parts = Parts::of(&stream, size).and_then(|parts| {
            (0..parts.count()).for_each(|part| parts.unpack(part));
            parts.finish()
        });
        if let Some((bytes, read)) = parts {
            let mut whole = Vec::new();
            assert_eq!(deflate::unpack_more(&stream, wrapper, usize::MAX, &mut whole), Ok(read));
            assert!(bytes == whole, "parts of {size} bytes give something else");
        }
    }
}

/// Content for a stream with many blocks, in pieces, and whether a block ends behind each of them. Matches reach as far
/// back as they can.
fn pieces(choices: &mut Choices) -> Vec<(Vec<u8>, bool)> {
    let (mut all, mut pieces) = (Vec::new(), Vec::new());
    for number in 0..4 + choices.below(28) {
        let (how, size, far) = (choices.byte(), 1 + choices.below(12_000), 1 + choices.below(1 << 15));
        let mut state = (usize::from(how) + number) as u64;
        let first = all.len();
        for i in 0..size {
            state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29) ^ 0x55;
            let letter = b' ' + (state >> 20) as u8 % (2 + how / 4);
            all.push(match how % 4 {
                0 | 1 => letter,
                2 if i % 300 > 2 && far <= all.len() => all[all.len() - far],
                2 => letter,
                _ => how,
            });
        }
        pieces.push((all[first..].to_vec(), how & 32 == 0));
    }
    pieces
}

/// One long stream of gzip in parts on several threads, which guess where its blocks begin.
pub fn deflate_parts(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (is_ours, level) = (choices.below(4) == 0, choices.below(10) as u32);
    let (size, threads) = (choices.pick(&[1000, 300, 5000, 20_000, 60_000]), 1 + choices.below(3));
    let mut damages = Choices::new(choices.bytes(16));
    let is_damaged = choices.below(4) == 3;
    let pieces = pieces(choices);
    let content: Vec<u8> = pieces.iter().flat_map(|(piece, _)| piece).copied().collect();
    let mut stream = Vec::new();
    if is_ours {
        stream.resize(Packer::most(content.len()), 0);
        let used = Packer::default().pack(&content, Wrapper::Gzip, &mut stream);
        stream.truncate(used.expect("there is room for all"));
    } else {
        let mut packer = flate2::write::GzEncoder::new(&mut stream, Compression::new(level));
        for (piece, ends) in &pieces {
            packer.write_all(piece).expect("it goes to memory");
            if *ends {
                packer.flush().expect("it goes to memory");
            }
        }
        packer.finish().expect("it goes to memory");
    }
    if is_damaged {
        damage(&mut damages, &mut stream);
    }
    let mut whole = Vec::new();
    let read = deflate::unpack_more(&stream, Wrapper::Gzip, 1 << 24, &mut whole);
    assert!(is_damaged || read == Ok(stream.len()) && whole == content);
    let Some(parts) = Parts::of(&stream, size) else {
        return;
    };
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        let work = || {
            while let Some(part) = Some(next.fetch_add(1, Relaxed)).filter(|&part| part < parts.count()) {
                parts.unpack(part);
            }
        };
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        // Without this, a thread can still have memory of its own when the sanitizer looks for what is lost.
        workers
            .into_iter()
            .for_each(|worker| worker.join().expect("it does not panic"));
    });
    if let Some((bytes, used)) = parts.finish() {
        assert!(
            (Ok(used), &bytes) == (read, &whole),
            "parts of {size} bytes give something else"
        );
    }
}

/// Streams that are unpacked at the same time.
struct Together<'a> {
    left: Vec<Job<'a, usize>>,
    done: Vec<Option<Result<(usize, usize), Trouble>>>,
}

impl<'a> Jobs<'a> for Together<'a> {
    type Label = usize;

    fn next(&mut self) -> Option<Job<'a, usize>> {
        self.left.pop()
    }

    fn done(&mut self, job: Job<'a, usize>, result: Result<(usize, usize), Trouble>) {
        assert!(self.done[job.label].replace(result).is_none(), "a job is done twice");
    }
}

/// DEFLATE, several streams at the same time.
pub fn deflate_together(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let wrapper = choices.pick(&WRAPPERS);
    let count = 1 + choices.below(7);
    let mut streams = Vec::new();
    for _ in 0..count {
        let room = choices.below(1 << 13);
        let size = choices.below(1 << 10);
        streams.push((stream(&mut Choices::new(choices.bytes(size)), wrapper), room));
    }
    let mut rooms: Vec<Vec<u8>> = streams.iter().map(|(_, room)| vec![0; *room]).collect();
    let left = streams.iter().zip(&mut rooms).enumerate();
    let mut jobs = Together {
        left: left
            .map(|(label, ((packed, _), out))| Job { packed, out, label })
            .collect(),
        done: vec![None; streams.len()],
    };
    Unpacker::default().unpack_each(wrapper, &mut jobs);
    for (i, unpacked) in jobs.done.into_iter().enumerate() {
        let (packed, room) = &streams[i];
        let unpacked = unpacked.expect("every job is done");
        compare(
            &format!("stream {i}"),
            unpacked,
            &rooms[i],
            &inflate(packed, wrapper, *room),
        );
    }
}

/// BZIP2, one stream and all that follow each other.
pub fn bzip2(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (most, at_once) = (
        choices.pick(&[1 << 20, 0, 1, 1000]) + choices.below(100),
        1 + choices.below(8),
    );
    let stream = match choices.below(4) {
        0 => [b"BZh1", choices.rest()].concat(),
        how => {
            let mut damages = Choices::new(choices.bytes(16));
            let split = usize::from(choices.byte());
            let bytes = content(choices);
            let (first, second) = bytes.split_at(split.min(bytes.len()));
            let mut out = Vec::new();
            for bytes in [first, second] {
                if how == 1 {
                    packed_bzip2::Packer::default().pack(bytes, &mut out);
                } else {
                    let level = bzip2::Compression::new(1 + split as u32 % 9);
                    _ = bzip2::read::BzEncoder::new(bytes, level).read_to_end(&mut out);
                }
            }
            damage(&mut damages, &mut out);
            out
        }
    };
    let theirs = {
        let mut out = Vec::new();
        let done = bzip2::read::BzDecoder::new(&stream[..])
            .take(most as u64 + 1)
            .read_to_end(&mut out);
        done.ok().filter(|_| out.len() <= most).map(|_| out)
    };
    let mut ours = vec![1; 3];
    let done = packed_bzip2::Unpacker::default().unpack(&stream, most, &mut ours);
    assert!(done.map(|()| ours) == theirs, "one stream");

    let run = |count: usize, work: &(dyn Fn(usize) + Sync)| (0..count).for_each(work);
    let mut all = b"before".to_vec();
    let read = packed_bzip2::unpack_together(&stream, at_once, &run, &mut all);
    let (mut expected, mut rest) = (b"before".to_vec(), &stream[..read]);
    while !rest.is_empty() {
        let mut one = bzip2::bufread::BzDecoder::new(rest);
        one.read_to_end(&mut expected).expect("these streams are right");
        rest = one.into_inner();
    }
    assert!(all == expected, "{at_once} blocks at once");
}
