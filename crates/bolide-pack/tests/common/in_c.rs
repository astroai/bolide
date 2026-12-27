//! What zlib and libbz2 in C make of a stream. Both are on nearly every system. Where they are not, there is nothing to
//! compare with, and the tests say so.

use std::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};
use std::ptr;

use bolide_pack::deflate::{Trouble, Wrapper};

use super::Random;

/// `z_stream` of `zlib.h`.
#[repr(C)]
struct Stream {
    next_in: *const u8,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    functions: [*mut c_void; 3],
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

type Work = unsafe extern "C" fn(*mut Stream, c_int) -> c_int;
type End = unsafe extern "C" fn(*mut Stream) -> c_int;
type Buffer = [*mut c_void; 2];

pub struct Zlib {
    inflate_init: unsafe extern "C" fn(*mut Stream, c_int, *const c_char, c_int) -> c_int,
    inflate: Work,
    inflate_end: End,
    deflate_init: unsafe extern "C" fn(*mut Stream, c_int, c_int, c_int, c_int, c_int, *const c_char, c_int) -> c_int,
    deflate: Work,
    deflate_params: unsafe extern "C" fn(*mut Stream, c_int, c_int) -> c_int,
    deflate_end: End,
}

pub struct Bzip2 {
    pack: unsafe extern "C" fn(*mut u8, *mut c_uint, *const u8, c_uint, c_int, c_int, c_int) -> c_int,
    unpack: unsafe extern "C" fn(*mut u8, *mut c_uint, *const u8, c_uint, c_int, c_int) -> c_int,
}

fn library(names: &[&CStr]) -> Option<*mut c_void> {
    // SAFETY: the names end with a 0.
    let open = |name: &&CStr| unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) };
    let found = names.iter().map(open).find(|library| !library.is_null());
    if found.is_none() {
        eprintln!("there is no {names:?} to compare with");
    }
    found
}

/// # Safety
/// `F` has to be the type of the function.
unsafe fn function<F>(library: *mut c_void, name: &CStr) -> F {
    // SAFETY: as above, and a pointer to a function is as large as any other.
    unsafe {
        let found = libc::dlsym(library, name.as_ptr());
        assert!(
            !found.is_null() && size_of::<F>() == size_of::<Buffer>() / 2,
            "{name:?}"
        );
        std::mem::transmute_copy(&found)
    }
}

impl Stream {
    /// Without functions of our own for memory.
    fn new() -> Stream {
        Stream {
            next_in: ptr::null(),
            avail_in: 0,
            total_in: 0,
            next_out: ptr::null_mut(),
            avail_out: 0,
            total_out: 0,
            msg: ptr::null(),
            state: ptr::null_mut(),
            functions: [ptr::null_mut(); 3],
            data_type: 0,
            adler: 0,
            reserved: 0,
        }
    }
}

const VERSION: (&CStr, c_int) = (c"1.2.11", size_of::<Stream>() as c_int);

/// How zlib says what is around a stream, together with the logarithm of its window.
fn bits_of(wrapper: Wrapper, window: usize) -> c_int {
    match wrapper {
        Wrapper::None => -(window as c_int),
        Wrapper::Zlib => window as c_int,
        Wrapper::Gzip => window as c_int + 16,
    }
}

impl Zlib {
    pub fn new() -> Option<Zlib> {
        let library = library(&[c"libz.so.1", c"libz.1.dylib"])?;
        // SAFETY: these are the types in `zlib.h`.
        unsafe {
            Some(Zlib {
                inflate_init: function(library, c"inflateInit2_"),
                inflate: function(library, c"inflate"),
                inflate_end: function(library, c"inflateEnd"),
                deflate_init: function(library, c"deflateInit2_"),
                deflate: function(library, c"deflate"),
                deflate_params: function(library, c"deflateParams"),
                deflate_end: function(library, c"deflateEnd"),
            })
        }
    }

    /// All bytes that come out, up to one more than there is `room` for, and how many go in when the stream is right.
    pub fn unpack(&self, packed: &[u8], wrapper: Wrapper, room: usize) -> (Vec<u8>, Result<usize, Trouble>) {
        let (mut stream, mut out) = (Stream::new(), vec![0_u8; room + 1]);
        // SAFETY: the stream has the bytes and the room that it says, and they stay where they are until its end.
        unsafe {
            let begun = (self.inflate_init)(&mut stream, bits_of(wrapper, 15), VERSION.0.as_ptr(), VERSION.1);
            assert_eq!(begun, 0);
            (stream.next_in, stream.avail_in) = (packed.as_ptr(), packed.len() as c_uint);
            (stream.next_out, stream.avail_out) = (out.as_mut_ptr(), out.len() as c_uint);
            let result = loop {
                let before = (stream.avail_in, stream.avail_out);
                let code = (self.inflate)(&mut stream, 0);
                if stream.total_out as usize > room {
                    break Err(Trouble::TooLong);
                }
                match code {
                    1 => break Ok(stream.total_in as usize),
                    0 if (stream.avail_in, stream.avail_out) != before => {}
                    0 | -5 => break Err(Trouble::Cut),
                    _ => break Err(Trouble::Invalid),
                }
            };
            out.truncate(stream.total_out as usize);
            (self.inflate_end)(&mut stream);
            (out, result)
        }
    }

    /// A stream with random settings, which can change in the middle of it.
    pub fn pack(&self, random: &mut Random, bytes: &[u8], wrapper: Wrapper) -> Vec<u8> {
        let (mut stream, mut out) = (Stream::new(), vec![0_u8; 2 * bytes.len() + 100_000]);
        let setting = |random: &mut Random| (random.below(10) as c_int, random.below(5) as c_int);
        let (window, memory) = (bits_of(wrapper, 9 + random.below(7)), 1 + random.below(9) as c_int);
        let (level, strategy) = setting(random);
        // SAFETY: as above.
        unsafe {
            let version = VERSION.0.as_ptr();
            let begun = (self.deflate_init)(&mut stream, level, 8, window, memory, strategy, version, VERSION.1);
            assert_eq!(begun, 0);
            (stream.next_out, stream.avail_out) = (out.as_mut_ptr(), out.len() as c_uint);
            let mut rest = bytes;
            for _ in 0..random.below(6) {
                let now;
                (now, rest) = rest.split_at(random.below(rest.len() + 1));
                (stream.next_in, stream.avail_in) = (now.as_ptr(), now.len() as c_uint);
                // All ways to flush but the one that ends the stream.
                let code = (self.deflate)(&mut stream, random.pick(&[0, 1, 2, 3, 5]));
                assert!([0, -5].contains(&code) && stream.avail_in == 0, "{code}");
                if random.below(3) == 0 {
                    let (level, strategy) = setting(random);
                    (self.deflate_params)(&mut stream, level, strategy);
                }
            }
            (stream.next_in, stream.avail_in) = (rest.as_ptr(), rest.len() as c_uint);
            assert_eq!((self.deflate)(&mut stream, 4), 1);
            out.truncate(stream.total_out as usize);
            (self.deflate_end)(&mut stream);
        }
        out
    }
}

impl Bzip2 {
    pub fn new() -> Option<Bzip2> {
        let library = library(&[c"libbz2.so.1.0", c"libbz2.so.1", c"libbz2.dylib"])?;
        // SAFETY: these are the types in `bzlib.h`.
        unsafe {
            Some(Bzip2 {
                pack: function(library, c"BZ2_bzBuffToBuffCompress"),
                unpack: function(library, c"BZ2_bzBuffToBuffDecompress"),
            })
        }
    }

    pub fn pack(&self, bytes: &[u8], level: usize) -> Vec<u8> {
        let mut out = vec![0; 2 * bytes.len() + 1000];
        let mut size = out.len() as c_uint;
        let count = bytes.len() as c_uint;
        // SAFETY: both have as many bytes as this says.
        let code = unsafe { (self.pack)(out.as_mut_ptr(), &mut size, bytes.as_ptr(), count, level as c_int, 0, 0) };
        assert_eq!(code, 0);
        out.truncate(size as usize);
        out
    }

    /// The content of a stream, if it is right and has at most `most` bytes.
    pub fn unpack(&self, packed: &[u8], most: usize) -> Option<Vec<u8>> {
        let mut out = vec![0; most + 1];
        let mut size = most as c_uint;
        let count = packed.len() as c_uint;
        // SAFETY: as above.
        let code = unsafe { (self.unpack)(out.as_mut_ptr(), &mut size, packed.as_ptr(), count, 0, 0) };
        out.truncate(size as usize);
        (code == 0).then_some(out)
    }
}
