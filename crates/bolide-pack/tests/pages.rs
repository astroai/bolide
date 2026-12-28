//! Streams and rooms right next to pages that nobody may touch, and what zlib in C says about the same streams.
//!
//! The other tests see when bytes are written behind a room, but nothing else shows one that is read too far.
#![cfg(unix)]

mod common;

use bolide_pack::deflate::{self, Job, Packer, Parts, Trouble, Unpacker, Wrapper};
use common::in_c::Zlib;
use common::pages::Guarded;
use common::{Random, Together, WRAPPERS, cases, random_bytes, random_numbers, random_stream, unpack_parts};

fn some_bytes(random: &mut Random, most: usize) -> Vec<u8> {
    if random.below(2) == 0 {
        random_bytes(random, most)
    } else {
        let count = random.below(most + 1);
        random_numbers(random, count)
    }
}

/// A stream of zlib or one with codes that nobody would choose, and maybe damaged: once in `rarely` times each way.
fn some_stream(zlib: &Zlib, random: &mut Random, wrapper: Wrapper, most: usize, rarely: usize) -> Vec<u8> {
    let mut stream = if wrapper == Wrapper::None && random.below(2) == 0 {
        random_stream(random)
    } else {
        let bytes = some_bytes(random, most);
        zlib.pack(random, &bytes, wrapper)
    };
    if random.below(rarely) == 0 {
        stream.truncate(random.below(stream.len() + 1));
    }
    if random.below(rarely) == 0 && !stream.is_empty() {
        let within = random.pick(&[20, 100, usize::MAX]).min(stream.len());
        stream[random.below(within)] ^= 1 << random.below(8);
    }
    stream
}

/// What we say about a stream and its content is what zlib says.
fn agree(
    ours: Result<(usize, usize), Trouble>,
    out: &[u8],
    (bytes, theirs): &(Vec<u8>, Result<usize, Trouble>),
    about: &str,
) {
    match *theirs {
        Ok(size) => {
            assert_eq!(ours, Ok((size, bytes.len())), "{about}");
            assert!(out[..bytes.len()] == *bytes, "{about}");
        }
        // Where a stream is also damaged, nobody has to find the same first.
        Err(Trouble::TooLong) => assert!(ours.is_err(), "{about}"),
        Err(trouble) => assert_eq!(ours, Err(trouble), "{about}"),
    }
}

/// Unpack a stream by itself in every way. Returns whether it is right.
fn compare(zlib: &Zlib, stream: &[u8], wrapper: Wrapper, room: usize, about: &str) -> bool {
    let theirs = zlib.unpack(stream, wrapper, room);
    let (mut packed, mut out) = (Guarded::new(stream.len()), Guarded::new(room));
    for is_at_end in [true, false] {
        let (packed, out) = (packed.with(stream, is_at_end), out.part(room, is_at_end));
        agree(deflate::unpack(packed, wrapper, out), out, &theirs, about);
        for (width, mostly_literals) in [4, 9, 10, 11]
            .into_iter()
            .flat_map(|width| [(width, false), (width, true)])
        {
            let ours = deflate::unpack_with_tables(packed, wrapper, out, width, mostly_literals);
            agree(ours, out, &theirs, about);
        }
        let read = deflate::unpack_more(packed, wrapper, room, &mut Vec::new());
        assert_eq!(read, theirs.1, "{about}");
    }
    theirs.1.is_ok()
}

#[test]
fn nothing_is_read_or_written_too_far() {
    let Some(zlib) = Zlib::new() else { return };
    let (mut random, mut right) = (Random(1000), 0);
    let cases = cases(200);
    for case in 0..cases {
        let (wrapper, most) = (random.pick(&WRAPPERS), random.pick(&[3, 40, 300, 3000, 40_000]));
        let stream = some_stream(&zlib, &mut random, wrapper, most, 3);
        let size = zlib.unpack(&stream, wrapper, 5_000_000).0.len();
        let room = match random.below(8) {
            0 => random.below(size + 1),
            1 => size + 33,
            2 => size + 100,
            _ => size,
        };
        let about = format!(
            "case {case}, {wrapper:?}, {} bytes, room for {room} of {size}",
            stream.len()
        );
        right += u64::from(compare(&zlib, &stream, wrapper, room, &about));
    }
    assert!(
        right > cases / 4 && right < cases * 3 / 4,
        "{right} of {cases} are right"
    );
}

#[test]
fn many_streams_together_stay_in_their_places() {
    let Some(zlib) = Zlib::new() else { return };
    let mut random = Random(2000);
    let mut unpacker = Unpacker::default();
    for case in 0..cases(150) {
        let (wrapper, most) = (random.pick(&WRAPPERS), random.pick(&[3, 300, 3000, 30_000, 100_000]));
        let streams: Vec<_> = (0..1 + random.below(7))
            .map(|_| {
                let stream = some_stream(&zlib, &mut random, wrapper, most, 6);
                let size = zlib.unpack(&stream, wrapper, 5_000_000).0.len();
                let room = match random.below(10) {
                    0 => random.below(size + 1),
                    1 => size + 39,
                    2 => size + 40,
                    3 => size + 500,
                    _ => size,
                };
                (stream, room)
            })
            .collect();
        let held = streams.iter();
        let mut held: Vec<_> = held
            .map(|(stream, room)| (Guarded::new(stream.len()), Guarded::new(*room)))
            .collect();
        for is_at_end in [true, false] {
            let all = streams.iter().zip(&mut held).enumerate();
            let left = all.map(|(label, ((stream, room), (packed, out)))| Job {
                packed: packed.with(stream, is_at_end),
                out: out.part(*room, is_at_end),
                label,
            });
            let mut jobs = Together {
                left: left.collect(),
                done: vec![None; streams.len()],
                under_way: 0,
            };
            unpacker.unpack_each(wrapper, &mut jobs);
            let done = jobs.done;
            for (i, (((stream, room), (_, out)), ours)) in streams.iter().zip(&mut held).zip(done).enumerate() {
                let theirs = zlib.unpack(stream, wrapper, *room);
                let about = format!("case {case}, {wrapper:?}, stream {i}");
                agree(ours.unwrap(), out.part(*room, is_at_end), &theirs, &about);
            }
        }
    }
}

#[test]
fn every_bit_and_every_cut_counts() {
    let Some(zlib) = Zlib::new() else { return };
    let mut random = Random(3000);
    for case in 0..cases(2) {
        let wrapper = random.pick(&WRAPPERS);
        let bytes = some_bytes(&mut random, 100);
        let mut stream = zlib.pack(&mut random, &bytes, wrapper);
        for bit in 0..8 * stream.len() {
            stream[bit / 8] ^= 1 << (bit % 8);
            compare(
                &zlib,
                &stream,
                wrapper,
                bytes.len(),
                &format!("case {case}, {wrapper:?}, bit {bit}"),
            );
            stream[bit / 8] ^= 1 << (bit % 8);
        }
        for size in 0..stream.len() {
            let about = format!("case {case}, {wrapper:?}, cut at {size}");
            assert!(!compare(&zlib, &stream[..size], wrapper, bytes.len(), &about));
        }
    }
}

#[test]
fn the_packer_stays_in_its_place() {
    let Some(zlib) = Zlib::new() else { return };
    let (mut random, mut packer) = (Random(4000), Packer::default());
    for case in 0..cases(200) {
        let (wrapper, most) = (
            random.pick(&WRAPPERS),
            random.pick(&[3, 70, 300, 3000, 70_000, 300_000]),
        );
        let bytes = some_bytes(&mut random, most);
        let mut given = Guarded::new(bytes.len());
        let given = given.with(&bytes, true);
        let mut stream = vec![0; Packer::most(bytes.len())];
        let size = packer.pack(given, wrapper, &mut stream).unwrap();
        assert!(
            zlib.unpack(&stream[..size], wrapper, bytes.len()) == (bytes, Ok(size)),
            "case {case}"
        );
        let mut exact = Guarded::new(size);
        let exact = exact.part(size, true);
        assert_eq!(packer.pack(given, wrapper, exact), Some(size), "case {case}");
        assert!(*exact == stream[..size], "case {case}");
        assert_eq!(packer.pack(given, wrapper, &mut exact[1..]), None, "case {case}");
    }
}

#[test]
fn threads_give_the_right_bytes_or_none() {
    let Some(zlib) = Zlib::new() else { return };
    let (mut random, mut right) = (Random(5000), 0);
    let cases = cases(9);
    for case in 0..cases {
        let (mut bytes, size) = (Vec::new(), random.pick(&[1000, 70_000, 400_000, 1_500_000]));
        while bytes.len() < size {
            let most = 1 + random.below(size);
            bytes.extend(some_bytes(&mut random, most));
        }
        let mut stream = zlib.pack(&mut random, &bytes, Wrapper::Gzip);
        if random.below(4) == 0 {
            let other = zlib.pack(&mut random, &bytes[..bytes.len() / 3], Wrapper::Gzip);
            stream = if random.below(2) == 0 {
                [stream, other]
            } else {
                [other, stream]
            }
            .concat();
        }
        let place = random.below(stream.len());
        match random.below(8) {
            0 | 1 => stream[place] ^= 1 << random.below(8),
            2 => stream.truncate(place.max(20)),
            _ => {}
        }
        let (bytes, theirs) = zlib.unpack(&stream, Wrapper::Gzip, 20_000_000);
        let mut packed = Guarded::new(stream.len());
        let packed = packed.with(&stream, true);
        for count in [2, 5, 33] {
            let parts = Parts::of(packed, (stream.len() / count).saturating_sub(20).max(1));
            if let Some((ours, read)) = unpack_parts(parts, 1 + random.below(3)) {
                right += 1;
                assert!(theirs == Ok(read) && ours == bytes, "case {case}, {count} parts");
            }
        }
    }
    assert!(right > cases, "{right} of {}", 3 * cases);
}

/// A part that somebody unpacks once more would write over what the next one has written already.
#[test]
fn a_part_is_unpacked_once_or_there_is_no_result() {
    let Some(zlib) = Zlib::new() else { return };
    let (mut random, mut some) = (Random(6000), 0);
    for case in 0..cases(9) {
        let bytes = random_numbers(&mut random, 1_000_000);
        let stream = zlib.pack(&mut random, &bytes, Wrapper::Gzip);
        let of = || Parts::of(&stream, (stream.len() / 4).max(1));
        let Some(parts) = of() else { continue };
        for part in 0..parts.count() {
            (0..=part).rev().for_each(|part| parts.unpack(part));
        }
        if let Some((ours, read)) = parts.finish() {
            some += 1;
            assert!(ours == bytes && read == stream.len(), "case {case}");
        }
        let parts = of().unwrap();
        (0..parts.count() - 1).for_each(|part| parts.unpack(part));
        let result = parts.finish();
        assert!(
            result.is_none_or(|(ours, _)| ours == bytes),
            "case {case}, without the last one"
        );
    }
    assert!(some > 2, "{some}");
}
