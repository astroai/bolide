//! DEFLATE against zlib-rs: the same bytes, the same streams that are refused, and streams that are as small.

mod common;

use bolide_pack::deflate::{self, Job, Packer, Parts, SPARE, Trouble, Unpacker, Wrapper};
use common::{
    Bits, Random, Together, WRAPPERS, cases, codes, packed, push_codes, random_bytes, random_numbers, random_stream,
    unpack_parts,
};
use flate2::{Decompress, FlushDecompress, Status};

/// What zlib-rs makes of a stream: all bytes that come out, and how many go in when it is right.
fn expected(stream: &[u8], wrapper: Wrapper, room: usize) -> (Vec<u8>, Result<usize, Trouble>) {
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

/// Unpack in every way, compare all of it with zlib-rs, and return whether the stream is right.
fn compare(stream: &[u8], wrapper: Wrapper, room: usize, about: &str) -> bool {
    let (bytes, result) = expected(stream, wrapper, room);
    let mut out = vec![0xaa; room + 64];
    let unpacked = deflate::unpack(stream, wrapper, &mut out[..room]);
    assert!(out[room..] == [0xaa; 64], "{about}: bytes behind the room");
    check(&unpacked, &out, &bytes, &result, about);
    let (width, mostly_literals) = (4 + stream.len() % 8, bytes.len() % 2 == 0);
    let unpacked = deflate::unpack_with_tables(stream, wrapper, &mut out[..room], width, mostly_literals);
    let about = &format!("{about}, tables of {width} bits, mostly literals: {mostly_literals}");
    assert!(out[room..] == [0xaa; 64], "{about}: bytes behind the room");
    check(&unpacked, &out, &bytes, &result, about);
    let mut more = b"before".to_vec();
    let read = deflate::unpack_more(stream, wrapper, room, &mut more);
    match result {
        Err(Trouble::TooLong) => assert!(read.is_err(), "{about}"),
        _ => assert_eq!(read, result, "{about}"),
    }
    // Files that are cut can be read as far as they go.
    assert!(
        more[..6] == *b"before" && (matches!(read, Err(Trouble::Invalid | Trouble::TooLong)) || more[6..] == bytes),
        "{about}: {} {}",
        more.len() - 6,
        bytes.len()
    );
    result.is_ok()
}

/// Compare what we unpacked into `out` with what zlib-rs made of the same stream.
fn check(
    unpacked: &Result<(usize, usize), Trouble>,
    out: &[u8],
    bytes: &[u8],
    result: &Result<usize, Trouble>,
    about: &str,
) {
    match *result {
        Ok(size) => {
            assert_eq!(*unpacked, Ok((size, bytes.len())), "{about}");
            assert!(out[..bytes.len()] == *bytes, "{about}");
        }
        // Where a stream is also too long, nobody has to find the same first.
        Err(Trouble::TooLong) => assert!(unpacked.is_err(), "{about}"),
        Err(trouble) => assert_eq!(*unpacked, Err(trouble), "{about}"),
    }
}

/// Unpack streams together, each with its room, and compare each with zlib-rs. Returns how many are right.
fn compare_together(unpacker: &mut Unpacker, streams: &[(Vec<u8>, usize)], wrapper: Wrapper, about: &str) -> usize {
    const GAP: usize = 64;
    let mut out = vec![0xaa; streams.iter().map(|(_, room)| room + GAP).sum()];
    let (mut left, mut rest) = (Vec::new(), &mut out[..]);
    for (label, (packed, room)) in streams.iter().enumerate() {
        let (out, more) = rest.split_at_mut(room + GAP);
        left.push(Job {
            packed,
            out: &mut out[..*room],
            label,
        });
        rest = more;
    }
    let mut jobs = Together {
        left,
        done: vec![None; streams.len()],
        under_way: 0,
    };
    unpacker.unpack_each(wrapper, &mut jobs);
    let (done, mut right, mut rest) = (jobs.done, 0, &out[..]);
    for (i, ((packed, room), unpacked)) in streams.iter().zip(done).enumerate() {
        let (out, more) = rest.split_at(room + GAP);
        rest = more;
        let about = format!("{about}, stream {i} of {}, room for {room} bytes", streams.len());
        let (bytes, result) = expected(packed, wrapper, *room);
        assert!(out[*room..] == [0xaa; GAP], "{about}: bytes behind the room");
        check(&unpacked.expect(&about), out, &bytes, &result, &about);
        right += usize::from(result.is_ok());
    }
    right
}

#[test]
fn unpacks_what_zlib_packs() {
    let mut random = Random(1);
    for case in 0..cases(2000) {
        let most = random.pick(&[10, 300, 5000, 100_000]);
        let bytes = random_bytes(&mut random, most);
        let (level, wrapper) = (random.below(10) as u32, random.pick(&WRAPPERS));
        let mut stream = packed(&bytes, level, wrapper);
        let behind = random.pick(&[0, 1, 20]);
        stream.extend(random.bytes(behind));
        let about = format!("case {case}, level {level}, {wrapper:?}");
        assert!(compare(&stream, wrapper, bytes.len(), &about));
        assert!(compare(&stream, wrapper, bytes.len() + random.below(500), &about));
        if !bytes.is_empty() {
            assert!(!compare(&stream, wrapper, random.below(bytes.len()), &about));
        }
    }
}

#[test]
fn unpacks_the_same_with_all_tables() {
    for seed in 0..cases(200) {
        let mut random = Random(seed);
        let n = random.below(1_000_000);
        let bytes = random_numbers(&mut random, n);
        let level = random.below(10) as u32;
        let stream = packed(&bytes, level, Wrapper::None);
        let mut out = vec![0; bytes.len()];
        for (width, mostly_literals) in (9..12).flat_map(|width| [(width, false), (width, true)]) {
            let unpacked = deflate::unpack_with_tables(&stream, Wrapper::None, &mut out, width, mostly_literals);
            let is_right = unpacked == Ok((stream.len(), bytes.len())) && out == bytes;
            assert!(
                is_right,
                "seed {seed}, level {level}, {width} bits, mostly literals: {mostly_literals}"
            );
        }
    }
}

#[test]
fn unpacks_codes_that_nobody_would_choose() {
    let mut random = Random(2);
    let mut right = 0;
    let cases = cases(5000);
    for case in 0..cases {
        let stream = random_stream(&mut random);
        let (bytes, result) = expected(&stream, Wrapper::None, 10_000_000);
        right += u64::from(result.is_ok());
        for room in [bytes.len(), bytes.len() + 1000] {
            compare(&stream, Wrapper::None, room, &format!("case {case}"));
        }
    }
    assert!(right > cases / 2 && right < cases, "{right} of {cases} are right");
}

#[test]
fn unpacks_matches_that_need_all_bits() {
    let mut random = Random(3);
    // Together, two literals can take 11 bits, which is the most that a look-up stands for. A match from far away takes
    // as many, and then the 13 extra ones of its distance.
    let mut symbols = [0; 258];
    symbols[..20].fill(5);
    symbols[20..39].fill(6);
    (symbols[256], symbols[257]) = (6, 4);
    let mut distances = [0; 30];
    distances[22..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 7]);
    let mut bits = Bits::default();
    bits.push(0b101, 3);
    push_codes(&mut bits, &symbols, &distances);
    let (symbols, distances) = (codes(&symbols), codes(&distances));
    for step in 0..60_000 {
        if step < 20_000 || random.below(10) > 0 {
            bits.push_code(symbols[random.below(20)]);
            bits.push_code(symbols[20 + random.below(19)]);
        } else {
            bits.push_code(symbols[257]);
            bits.push_code(distances[29]);
            bits.push(random.below(1 << 13), 13);
        }
    }
    bits.push_code(symbols[256]);
    let stream = bits.bytes();
    let (bytes, _) = expected(&stream, Wrapper::None, 200_000);
    assert!(compare(&stream, Wrapper::None, bytes.len(), "all bits"));
}

#[test]
fn refuses_the_same_damage_as_zlib() {
    let mut random = Random(3);
    let mut right = 0;
    let cases = cases(40_000);
    for case in 0..cases {
        let (mut stream, wrapper) = if random.below(2) == 0 {
            (random_stream(&mut random), Wrapper::None)
        } else {
            let (bytes, wrapper) = (random_bytes(&mut random, 3000), random.pick(&WRAPPERS));
            (packed(&bytes, random.below(10) as u32, wrapper), wrapper)
        };
        if random.below(3) == 0 {
            stream.truncate(random.below(stream.len() + 1));
        }
        for _ in 0..random.below(4).min(stream.len()) {
            // The start of the stream decides the most.
            let within = random.pick(&[20, 100, usize::MAX]).min(stream.len());
            stream[random.below(within)] ^= 1 << random.below(8);
        }
        let room = random.pick(&[100, 3000, 200_000]);
        let start = &stream[..stream.len().min(20)];
        let about = format!("case {case}, {wrapper:?}, {} bytes from {start:02x?} on", stream.len());
        right += u64::from(compare(&stream, wrapper, room, &about));
    }
    assert!(
        right > cases / 10 && right < cases * 9 / 10,
        "{right} of {cases} are right"
    );
}

#[test]
fn unpacks_many_together() {
    let mut random = Random(9);
    let mut unpacker = Unpacker::default();
    let (mut right, mut all) = (0, 0);
    for case in 0..cases(6000) {
        let wrapper = random.pick(&WRAPPERS);
        let is_large = random.below(50) == 0;
        let most = if is_large {
            400_000
        } else {
            random.pick(&[10, 300, 5000, 30_000])
        };
        let is_damaged = random.below(2) == 0;
        // Neighbours are often of one kind, as in an image.
        let mut kind = 0;
        let streams: Vec<_> = (0..random.below(9))
            .map(|i| {
                if i == 0 || random.below(4) == 0 {
                    kind = random.below(if wrapper == Wrapper::None { 4 } else { 3 });
                }
                let n = random.below(most + 1);
                let level = random.below(10) as u32;
                let (mut stream, size) = match kind {
                    0 => (packed(&random_bytes(&mut random, n), level, wrapper), n),
                    1 => (packed(&random_numbers(&mut random, n), level, wrapper), n),
                    // Nothing but literals.
                    2 => {
                        let bytes: Vec<u8> = (0..n).map(|_| (random.next() % 200) as u8).collect();
                        (packed(&bytes, level, wrapper), n)
                    }
                    _ => {
                        let stream = random_stream(&mut random);
                        let size = expected(&stream, wrapper, 1_000_000).0.len();
                        (stream, size)
                    }
                };
                if is_damaged && random.below(3) == 0 {
                    stream.truncate(random.below(stream.len() + 1));
                }
                if is_damaged && random.below(3) == 0 && !stream.is_empty() {
                    let within = random.pick(&[20, 100, usize::MAX]).min(stream.len());
                    stream[random.below(within)] ^= 1 << random.below(8);
                }
                let more = random.pick(&[0, 0, 1, SPARE, SPARE, 500]);
                let room = if random.below(10) == 0 {
                    random.below(size + 1)
                } else {
                    size + more
                };
                (stream, room)
            })
            .collect();
        all += streams.len();
        right += compare_together(&mut unpacker, &streams, wrapper, &format!("case {case}, {wrapper:?}"));
    }
    assert!(right > all / 2 && right < all * 9 / 10, "{right} of {all} are right");
}

#[test]
fn unpacks_one_stream_on_several_threads() {
    for seed in 0..cases(30) {
        let mut random = Random(seed);
        let mut bytes = Vec::new();
        let size = 100_000 + random.below(1_500_000);
        while bytes.len() < size {
            let n = 1 + random.below(size);
            bytes.extend(match random.below(4) {
                0 => random_bytes(&mut random, n),
                1 => random.bytes(n / 8),
                _ => random_numbers(&mut random, n),
            });
        }
        let level = random.pick(&[None, Some(0), Some(1), Some(1), Some(4), Some(6), Some(9)]);
        let mut stream = Vec::new();
        match level {
            Some(level) => stream = packed(&bytes, level, Wrapper::Gzip),
            None => Packer::default().pack_into(&bytes, Wrapper::Gzip, &mut stream).unwrap(),
        }
        let (size, threads) = (stream.len() / (1 + random.below(20)), 1 + random.below(4));
        let about = format!("seed {seed}, level {level:?}, parts of {size} bytes, {threads} threads");
        let all = unpack_parts(Parts::of(&stream, size - 20), threads);
        // The second part can only begin when the first one has as many bytes as a match can go back, and bytes that
        // are not packed can look like a block.
        assert!(all.is_some() || size < 34_000 || level == Some(0), "{about}");
        assert!(all.is_none_or(|all| all == (bytes, stream.len())), "{about}");

        // Whatever is wrong with a stream, this gives the right bytes or none.
        for _ in 0..3 {
            let place = random.below(stream.len());
            match random.below(4) {
                0 => stream.truncate(place.max(20)),
                1 => stream[place] = random.next() as u8,
                2 => stream[place] ^= 1 << random.below(8),
                _ => stream.extend_from_within(place..),
            }
            let mut bytes = Vec::new();
            let read = deflate::unpack_more(&stream, Wrapper::Gzip, usize::MAX, &mut bytes);
            let all = unpack_parts(Parts::of(&stream, size), threads);
            let is_right = all.is_none_or(|all| Ok(all.1) == read && all.0 == bytes);
            assert!(is_right, "{about}, damaged");
        }
    }
}

#[test]
fn reads_every_header_of_gzip() {
    let mut random = Random(4);
    let bytes = random_bytes(&mut random, 1000);
    let plain = packed(&bytes, 6, Wrapper::Gzip);
    let mut right = 0;
    for case in 0..cases(20_000) {
        let flags = random.next() as u8 & random.pick(&[0x1f, 0x1f, 0x1f, 0xff]);
        let mut stream = plain[..10].to_vec();
        stream[3] = flags;
        if flags & 4 != 0 {
            let size = random.below(300);
            stream.extend((size as u16).to_le_bytes());
            stream.extend(random.bytes(size));
        }
        for text in [8, 16] {
            if flags & text != 0 {
                stream.extend((0..random.below(50)).map(|_| 1 + random.below(255) as u8));
                stream.push(0);
            }
        }
        if flags & 2 != 0 {
            let mut check = flate2::Crc::new();
            check.update(&stream);
            stream.extend((check.sum() as u16).to_le_bytes());
        }
        let header = stream.len();
        stream.extend(&plain[10..]);
        match random.below(4) {
            0 => stream.truncate(random.below(stream.len() + 1)),
            1 => stream[random.below(header)] ^= 1 << random.below(8),
            _ => {}
        }
        right += u64::from(compare(
            &stream,
            Wrapper::Gzip,
            bytes.len(),
            &format!("case {case}, flags {flags}"),
        ));
    }
    assert!(right > 0);
}

/// Pack some bytes, and check that zlib-rs and we get them back. Returns how many the stream has.
fn check_packed(packer: &mut Packer, bytes: &[u8], wrapper: Wrapper, about: &str) -> usize {
    let mut stream = vec![0; Packer::most(bytes.len())];
    let size = packer.pack(bytes, wrapper, &mut stream).expect(about);
    let (out, result) = expected(&stream[..size], wrapper, bytes.len());
    assert!(result == Ok(size) && out == bytes, "{about}: {result:?}");
    assert!(compare(&stream[..size], wrapper, bytes.len(), about));
    size
}

#[test]
fn packs_what_zlib_unpacks() {
    let mut random = Random(5);
    let mut packer = Packer::default();
    for case in 0..cases(1000) {
        let most = random.pick(&[10, 300, 5000, 70_000, 400_000]);
        let bytes = if random.below(3) == 0 {
            random_bytes(&mut random, most)
        } else {
            let n = random.below(most + 1);
            random_numbers(&mut random, n)
        };
        let wrapper = random.pick(&WRAPPERS);
        let about = format!("case {case}, {wrapper:?}, {} bytes", bytes.len());
        let size = check_packed(&mut packer, &bytes, wrapper, &about);

        // What was packed before makes no difference, and neither does the room, if it is enough.
        let mut again = vec![0; size];
        let mut fresh = Packer::default();
        assert_eq!(fresh.pack(&bytes, wrapper, &mut again), Some(size), "{about}");
        let mut stream = vec![0; Packer::most(bytes.len())];
        assert_eq!(packer.pack(&bytes, wrapper, &mut stream), Some(size), "{about}");
        assert!(stream[..size] == again, "{about}");
        let less = random.below(size);
        assert_eq!(packer.pack(&bytes, wrapper, &mut again[..less]), None, "{about}");
        assert_eq!(packer.pack(&bytes, wrapper, &mut again[..size - 1]), None, "{about}");
    }
}

#[test]
fn packs_every_size() {
    let mut random = Random(6);
    let mut packer = Packer::default();
    let window = 1 << 16;
    let borders = [1 << 11, 1 << 12, window, 2 * window, 3 * window, 4 * window, 8 * window];
    let around = borders.into_iter().flat_map(|border| border - 3..border + 4);
    for n in (0..600).chain(around) {
        for wrapper in WRAPPERS {
            let bytes = random_numbers(&mut random, n);
            check_packed(&mut packer, &bytes, wrapper, &format!("{n} numbers, {wrapper:?}"));
            // One symbol, few of them, and all.
            check_packed(
                &mut packer,
                &vec![200; n],
                wrapper,
                &format!("{n} equal bytes, {wrapper:?}"),
            );
            let bytes: Vec<u8> = (0..n).map(|_| random.pick(&[0, 144, 255])).collect();
            check_packed(&mut packer, &bytes, wrapper, &format!("{n} of three, {wrapper:?}"));
            check_packed(
                &mut packer,
                &random.bytes(n),
                wrapper,
                &format!("{n} bytes, {wrapper:?}"),
            );
        }
    }
}

#[test]
fn packs_files_part_by_part() {
    let mut random = Random(7);
    let mut packer = Packer::default();
    let part = 1 << 20;
    for n in [0, 1, 5000, part - 1, part, part + 1, 3 * part, 5 * part + 77] {
        for wrapper in WRAPPERS {
            let bytes = random_numbers(&mut random, n);
            let mut stream = Vec::new();
            packer.pack_into(&bytes, wrapper, &mut stream).unwrap();
            let (out, result) = expected(&stream, wrapper, n);
            assert!(
                result == Ok(stream.len()) && out == bytes,
                "{n} bytes, {wrapper:?}: {result:?}"
            );
        }
    }
    let error = packer
        .pack_into(&[1; 100], Wrapper::Gzip, &mut [0; 20][..])
        .unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::WriteZero);
}

#[test]
fn packs_as_small_as_zlib() {
    let mut random = Random(8);
    let mut packer = Packer::default();
    let mut check = |bytes: Vec<u8>, about: &str| {
        let size = check_packed(&mut packer, &bytes, Wrapper::Zlib, about);
        let theirs = packed(&bytes, 2, Wrapper::Zlib).len();
        // Some of this noise takes a little more. That of images does not.
        assert!(
            size <= theirs + theirs / 25 + 8,
            "{about}: {size} bytes and not {theirs}"
        );
    };
    let shuffle = |numbers: &[u8], size: usize| -> Vec<u8> {
        (0..size)
            .flat_map(|i| numbers.iter().skip(i).step_by(size).copied())
            .collect()
    };
    for n in [2048, 100_000] {
        for noise in [3, 6, 9] {
            // The sum of two is not as flat as one.
            let mut pixels = || 1000 + random.below(1 << noise) as u32 + random.below(1 << noise) as u32;
            let shorts: Vec<u8> = (0..n).flat_map(|_| (pixels() as u16).to_be_bytes()).collect();
            check(shuffle(&shorts, 2), &format!("{n} shuffled shorts, {noise} bits"));
            check(shorts, &format!("{n} shorts, {noise} bits"));
            let integers: Vec<u8> = (0..n).flat_map(|_| pixels().to_be_bytes()).collect();
            check(shuffle(&integers, 4), &format!("{n} shuffled integers, {noise} bits"));
            check(integers, &format!("{n} integers, {noise} bits"));
        }
        let mask: Vec<u8> = (0..n)
            .map(|i| if i % 1000 < 300 || i % 331 < 5 { 128 } else { 0 })
            .collect();
        check(mask, &format!("a mask of {n} bytes"));
        check(vec![0; n], &format!("{n} zeros"));
    }
    // Few different numbers, so that far matches pay.
    let some: Vec<u32> = (0..500).map(|_| random.next() as u32).collect();
    let floats: Vec<u8> = (0..50_000).flat_map(|_| random.pick(&some).to_be_bytes()).collect();
    check(floats, "few different floats");
    // The farthest distance, and one more.
    for distance in [1 << 15, (1 << 15) + 1] {
        let noise = random.bytes(distance);
        check([&noise[..], &noise].concat(), &format!("noise again after {distance}"));
    }
}
