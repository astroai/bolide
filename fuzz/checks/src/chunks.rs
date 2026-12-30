//! The codecs for chunks of arrays: what was packed comes back, and other bytes give an error or other numbers.

use bolide_codecs::bits::Writer;
use bolide_codecs::zfp::Zfp;
use bolide_codecs::{Blosc, BloscCodec, Buffer, Decoder, Encoder, Result, Sort, Szip, Vbz};
use bolide_codecs::{jpegls, lz4, lz4_frames, lzf, shuffle, shuffle_bits, unshuffle, unshuffle_bits};

use crate::Choices;
use crate::blocks::{content, damage};
use crate::limits::{USUAL, within};

/// Unpacks twice, into memory with something else in it, and the answer has to be the same.
fn twice(room: usize, mut unpack: impl FnMut(&mut Decoder, &mut [u8]) -> Result<usize>) -> Option<Vec<u8>> {
    within(USUAL, || {
        let (mut one, mut other) = (vec![0; room], vec![0xff; room]);
        let mut decoder = Decoder::default();
        let done = [unpack(&mut decoder, &mut one), unpack(&mut decoder, &mut other)];
        let len = match done {
            [Ok(one), Ok(other)] if one == other => one,
            [Err(_), Err(_)] => return None,
            _ => panic!("the second time, it is something else: {done:?}"),
        };
        assert!(one[..len] == other[..len], "some bytes were never written");
        one.truncate(len);
        Some(one)
    })
}

/// Bytes that no encoder has written.
pub fn chunks(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (codec, room, how) = (choices.below(16), choices.below(1 << 16), choices.byte());
    let packed = choices.rest();
    twice(room, |decoder, out| {
        let size = usize::from(how).max(1);
        match codec {
            0 => decoder.zlib(packed, out),
            1 => decoder.gzip(packed, out),
            2 => decoder.zstd(packed, out),
            3 => decoder.bzip2(packed, out),
            4 => decoder.blosc(packed, out),
            5 => match packed.split_first_chunk() {
                Some((head, packed)) => decoder.blosc_block(head, packed, out).map(|()| out.len()),
                None => Ok(0),
            },
            6 | 7 => decoder.blosc_file(packed, out, codec - 5),
            8 if how % 2 == 1 => lz4_frames(packed, out),
            8 => lz4(packed, out),
            9 => lzf(packed, out),
            10 => unshuffle(size, packed, out),
            11 => unshuffle_bits(size, packed, out),
            12 => {
                let (head, packed) = packed.split_at(packed.len().min(24));
                Zfp::parse(head)?.unpack(packed, out)
            }
            13 => jpegls(packed, out),
            14 => {
                let vbz = Vbz {
                    version: (how >> 5 & 1).into(),
                    size: (how & 7).into(),
                    is_delta: how & 8 != 0,
                    is_zstd: how & 16 != 0,
                };
                decoder.vbz(vbz, packed, out)
            }
            _ => {
                let choices = &mut Choices::new(packed);
                let szip = Szip {
                    bits: size,
                    block: choices.below(256),
                    line: choices.below(1 << 16),
                    has_differences: choices.yes(),
                    is_big: choices.yes(),
                };
                szip.unpack(choices.rest(), out)
            }
        }
    });
}

/// Something that was packed comes back. Then it is damaged.
pub fn packed_chunks(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (codec, level, size) = (choices.below(10), choices.byte(), 1 + choices.below(256));
    let mut damages = Choices::new(choices.bytes(16));
    if codec == 9 {
        return packed_szip(choices, damages);
    }
    let bytes = content(choices);
    let (mut encoder, mut buffer) = (Encoder::default(), Buffer::default());
    let mut sorted = vec![0; bytes.len()];
    let done = match codec {
        0 if level >= 128 => encoder.gzip(level % 13, &bytes, &mut buffer).map(Some),
        0 => encoder.zlib(level % 13, &bytes, &mut buffer).map(Some),
        1 => encoder.zlib_of_numbers(&bytes, &mut buffer).map(Some),
        2 => encoder.zstd(i32::from(level % 43) - 20, &bytes, &mut buffer).map(Some),
        3 => encoder.bzip2(1 + u32::from(level % 9), &bytes, &mut buffer).map(Some),
        4 if level >= 128 => encoder.lz4_frame(&bytes, &mut buffer).map(Some),
        4 => encoder.lz4_block(&bytes, &mut buffer).map(Some),
        5 => encoder.lzf(&bytes, &mut buffer),
        6 => {
            use BloscCodec::{BloscLz, Lz4, Snappy, Zlib, Zstd};
            let how = Blosc {
                codec: [BloscLz, Lz4, Snappy, Zlib, Zstd][usize::from(level % 5)],
                level: level / 5 % 10,
                sort: [Sort::Nothing, Sort::Bytes, Sort::Bits][usize::from(level) / 50 % 3],
                size,
            };
            encoder.blosc(&how, &bytes, &mut buffer).map(Some)
        }
        7 => {
            shuffle(size, &bytes, &mut sorted);
            Ok(Some(bytes.len()))
        }
        _ => shuffle_bits(size, &bytes, &mut sorted).map(|()| Some(bytes.len())),
    };
    let Some(len) = done.expect("there is room for it") else {
        return;
    };
    let mut packed = if codec < 7 {
        buffer.bytes()[..len].to_vec()
    } else {
        sorted
    };
    let unpack = |packed: &[u8]| {
        twice(bytes.len(), |decoder, out| match codec {
            0 if level >= 128 => decoder.gzip(packed, out),
            0 | 1 => decoder.zlib(packed, out),
            2 => decoder.zstd(packed, out),
            3 => decoder.bzip2(packed, out),
            4 if level >= 128 => lz4_frames(packed, out),
            4 => lz4(packed, out),
            5 => lzf(packed, out),
            6 => decoder.blosc(packed, out),
            7 => unshuffle(size, packed, out),
            _ => unshuffle_bits(size, packed, out),
        })
    };
    assert!(unpack(&packed).as_ref() == Some(&bytes), "it does not come back");
    damage(&mut damages, &mut packed);
    unpack(&packed);
}

/// Nothing here packs with szip, so this has an encoder of its own, which makes odd choices.
fn packed_szip(choices: &mut Choices, mut damages: Choices) {
    let (bits, half) = (
        [8, 16, 12, 32, 64, 3, 20, 24, 1, 5][choices.below(10)],
        1 + choices.below(128),
    );
    let szip = Szip {
        bits,
        block: 2 * half,
        line: 1 + choices.below((4096 * 2 * half).min(1000)),
        has_differences: choices.yes(),
        is_big: choices.yes(),
    };
    let ways = choices.bytes(16);
    let bytes_each = match bits {
        ..=8 => 1,
        9..=16 => 2,
        17..=32 => 4,
        _ => 8,
    };
    let mut bytes = content(choices);
    bytes.truncate(bytes.len() / bytes_each * bytes_each);
    // Numbers that are packed as they are have no bits above those that count.
    let is_split = bits == 32 || bits == 64;
    let mut numbers: Vec<u32> = Vec::new();
    if is_split {
        let mut sorted = vec![0; bytes.len()];
        shuffle(bytes_each, &bytes, &mut sorted);
        numbers.extend(sorted.iter().map(|&byte| u32::from(byte)));
    } else {
        for bytes in bytes.chunks_exact_mut(bytes_each) {
            let number = bytes.iter().fold(0, |number, &byte| number << 8 | u32::from(byte)) & ((1 << bits) - 1);
            let four = if szip.is_big {
                number.to_be_bytes()
            } else {
                number.to_le_bytes()
            };
            bytes.copy_from_slice(if szip.is_big {
                &four[4 - bytes_each..]
            } else {
                &four[..bytes_each]
            });
            numbers.push(number);
        }
    }
    let mut packed = with_szip(&szip, if is_split { 8 } else { bits as u32 }, &numbers, ways);
    let unpack = |packed: &[u8]| twice(bytes.len(), |_, out| szip.unpack(packed, out));
    assert!(
        unpack(&packed).as_ref() == Some(&bytes),
        "it does not come back: {szip:?}"
    );
    damage(&mut damages, &mut packed);
    unpack(&packed);
}

/// `ways` says how each block is written, if that is possible.
fn with_szip(szip: &Szip, bits: u32, numbers: &[u32], ways: &[u8]) -> Vec<u8> {
    let most = (1_u64 << bits) as u32 - 1;
    let id_bits = [3, 4, 5, 5][(bits as usize - 1) / 8];
    let raw = (1 << id_bits) - 1;
    // A block as it is has no more than 5 bits in front, and the others are only for numbers with short codes.
    let mut out = vec![0; numbers.len().div_ceil(szip.line) * (szip.line + szip.block) * 24 + Writer::SPARE + 100];
    let mut writer = Writer::new(&mut out);
    let mut ways = ways.iter().copied().cycle();
    for line in numbers.chunks(szip.line) {
        let mut codes = vec![0; szip.line.next_multiple_of(szip.block)];
        codes[..line.len()].copy_from_slice(line);
        if szip.has_differences {
            for i in (1..line.len()).rev() {
                let (last, here) = (line[i - 1], line[i]);
                let (near, distance) = (last.min(most - last), last.abs_diff(here));
                codes[i] = match distance {
                    _ if distance > near => near + distance,
                    _ if here < last => 2 * distance - 1,
                    _ => 2 * distance,
                };
            }
        }
        let blocks: Vec<&[u32]> = codes.chunks(szip.block).collect();
        let needed = line.len().div_ceil(szip.block);
        let mut at = 0;
        while at < needed {
            let (block, way) = (blocks[at], ways.next().unwrap_or(0));
            let first = usize::from(at == 0 && szip.has_differences);
            let largest = block[first..].iter().max().map_or(0, |&number| number);
            let zeros = |writer: &mut Writer, n: u32| {
                (0..n).for_each(|_| writer.put(0, 1));
                writer.put(1, 1);
            };
            let head = |writer: &mut Writer, id: u32, is_pairs: Option<bool>| {
                writer.put(id.into(), id_bits);
                is_pairs.into_iter().for_each(|is_pairs| writer.put(is_pairs.into(), 1));
                if first == 1 && id != raw {
                    writer.put(block[0].into(), bits);
                }
            };
            let low = u32::from(way >> 2) % (raw - 1);
            if largest == 0 && way & 3 != 3 {
                let end = blocks.len().min(at / 64 * 64 + 64);
                let is_zero = |at: &usize| blocks[*at].iter().all(|&number| number == 0);
                let same = 1 + (at + 1..end).take_while(is_zero).count();
                head(&mut writer, 0, Some(false));
                let (count, code) = match same {
                    _ if at + same == end && way & 3 != 0 => (same, 4),
                    1..5 => (same, same - 1),
                    _ => (same, same),
                };
                zeros(&mut writer, code as u32);
                at += count;
                continue;
            }
            if largest <= 6 && way & 1 == 0 {
                head(&mut writer, 0, Some(true));
                for (i, pair) in block.chunks(2).enumerate() {
                    let one = if i == 0 && first == 1 { 0 } else { pair[0] };
                    let sum = one + pair[1];
                    zeros(&mut writer, sum * (sum + 1) / 2 + pair[1]);
                }
            } else if way & 3 != 3 && largest.checked_shr(low).unwrap_or(0) < 100 {
                head(&mut writer, low + 1, None);
                block[first..]
                    .iter()
                    .for_each(|number| zeros(&mut writer, number >> low));
                for number in &block[first..] {
                    writer.put(u64::from(*number) & ((1 << low) - 1), low);
                }
            } else {
                head(&mut writer, raw, None);
                block.iter().for_each(|&number| writer.put(number.into(), bits));
            }
            at += 1;
        }
    }
    writer.finish();
    out
}
