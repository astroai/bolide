//! What readers of files on servers rely on: how much is in memory, and how often somebody asks.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use bolide_base::array::Shared;
use bolide_base::slow::{Soon, expect_very_slow};
use bolide_base::{Error, Result, Source, pool};
use bolide_far::{Answer, Far, FarFile, Part, Store, Wanted};

/// A server with one long file of zeros. It knows how much of it is in our memory, and how many bytes it has sent.
#[derive(Default)]
struct Zeros {
    size: u64,
    /// From the question to the answer.
    trip: Duration,
    /// How long the store itself needs to send the questions.
    asks: Duration,
    questions: AtomicUsize,
    bytes: AtomicU64,
    failures: AtomicUsize,
    here: Arc<AtomicU64>,
    most: Arc<AtomicU64>,
}

struct Held(Vec<u8>, Arc<AtomicU64>);

impl AsRef<[u8]> for Held {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.1.fetch_sub(self.0.len() as u64, Relaxed);
    }
}

struct Later {
    due: Instant,
    bytes: u64,
    is_failure: bool,
    here: Arc<AtomicU64>,
    most: Arc<AtomicU64>,
}

impl Answer for Later {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        std::thread::sleep(self.due.saturating_duration_since(Instant::now()));
        if self.is_failure {
            return Err(Error::File("the server is busy".into()));
        }
        let now = self.here.fetch_add(self.bytes, Relaxed) + self.bytes;
        self.most.fetch_max(now, Relaxed);
        Ok(Some(Arc::new(Held(vec![0; self.bytes as usize], self.here.clone()))))
    }
}

impl Store for Zeros {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        std::thread::sleep(self.asks);
        let answer = |wanted: &Wanted| {
            let Part::Between(start, end) = wanted.part else {
                unreachable!()
            };
            self.questions.fetch_add(1, Relaxed);
            self.bytes.fetch_add(end - start, Relaxed);
            let left = self.failures.load(Relaxed);
            self.failures.store(left.saturating_sub(1), Relaxed);
            Box::new(Later {
                due: Instant::now() + self.trip,
                bytes: end - start,
                is_failure: left > 0,
                here: self.here.clone(),
                most: self.most.clone(),
            }) as Box<dyn Answer>
        };
        Ok(wanted.iter().map(answer).collect())
    }

    fn size(&self) -> Result<u64> {
        Ok(self.size)
    }
}

#[test]
fn an_error_does_not_stay_because_a_neighbour_came_with_it() {
    let server = Arc::new(Zeros {
        size: 1 << 20,
        failures: 1.into(),
        ..Zeros::default()
    });
    let file = FarFile::open(server.clone()).unwrap();
    // They are so close that it is one question, and that fails.
    file.begin(&[0..70_000, 80_000..160_000]);
    assert!(file.read_range(0..70_000).is_err());
    let again = file.read_range(0..70_000);
    assert!(
        again.is_ok(),
        "{:?}, after {} questions",
        again.err(),
        server.questions.load(Relaxed)
    );
}

#[test]
fn what_lies_between_the_parts_counts_as_memory_too() {
    let server = Arc::new(Zeros {
        size: 4 << 30,
        ..Zeros::default()
    });
    let file = FarFile::open(server.clone()).unwrap();
    // 100 bytes every 50 KB, such as one column of a table with long rows. All of them have 8 MB.
    let parts: Vec<_> = (0..80_000).map(|i| i * 50_000..i * 50_000 + 100).collect();
    for parts in parts.chunks(1000) {
        file.begin(parts);
        for part in parts {
            file.read_range(part.clone()).unwrap();
        }
    }
    let most = server.most.load(Relaxed) >> 20;
    assert!(most <= 128, "{most} MB in memory");
}

#[test]
fn only_what_comes_counts_as_asked_for() {
    let server = Arc::new(Zeros {
        size: 40 << 30,
        ..Zeros::default()
    });
    let file = FarFile::open(server.clone()).unwrap();
    // What lies between those parts comes with them, so that they are far too much for one time.
    let close: Vec<_> = (0..80_000).map(|i| i * 50_000..i * 50_000 + 100).collect();
    file.begin(&close);
    let sent = server.bytes.swap(0, Relaxed) >> 20;
    assert!((128..=264).contains(&sent), "{sent} MB");
    // Between these is much more, and it stays where it is.
    let first = 8_u64 << 30;
    let apart: Vec<_> = (0..1000).map(|i| first + (i << 24)..first + (i << 24) + 100).collect();
    server.questions.store(0, Relaxed);
    file.begin(&apart);
    let asked = (server.questions.load(Relaxed), server.bytes.load(Relaxed));
    assert_eq!(asked, (1000, 100_000));
}

#[test]
fn soon_helps_a_file_on_a_server() {
    const PIECE: u64 = 1 << 20;
    const COUNT: usize = 256;
    let size = COUNT as u64 * PIECE;
    let server = Arc::new(Zeros {
        size,
        trip: Duration::from_millis(20),
        ..Zeros::default()
    });
    let file = FarFile::open(server.clone()).unwrap();
    expect_very_slow();
    let ranges = |i: usize, each: &mut dyn FnMut(std::ops::Range<u64>)| each(i as u64 * PIECE..(i as u64 + 1) * PIECE);
    let soon = Soon::new(&file, COUNT, size, &ranges);
    let start = Instant::now();
    pool::run_each((0..COUNT).collect(), 2, |i| {
        soon.ask(i);
        file.read_range(i as u64 * PIECE..(i as u64 + 1) * PIECE).map(drop)
    })
    .unwrap();
    let (sent, took) = (server.bytes.load(Relaxed), start.elapsed());
    assert!(
        sent <= size + size / 8,
        "{} MB for a file of {} MB, in {took:?}",
        sent >> 20,
        size >> 20
    );
}

#[test]
fn nobody_asks_twice() {
    let server = Arc::new(Zeros {
        size: 1 << 20,
        asks: Duration::from_millis(5),
        ..Zeros::default()
    });
    let (far, all) = (Far::new(server.clone()), Barrier::new(8));
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                all.wait();
                let part = Wanted {
                    path: String::new(),
                    part: Part::Between(0, 1000),
                };
                far.ask(&[part]).unwrap()[0].wait().unwrap();
            });
        }
    });
    assert_eq!(server.questions.load(Relaxed), 1);
}

#[test]
fn many_small_parts_take_no_time_to_find() {
    let server = Arc::new(Zeros {
        size: 1 << 30,
        ..Zeros::default()
    });
    let file = FarFile::open(server).unwrap();
    let once = |count: u64| {
        let parts: Vec<_> = (0..count).map(|i| i * 1000..i * 1000 + 500).collect();
        file.begin(&parts);
        let start = Instant::now();
        let mut out = [0; 500];
        parts
            .iter()
            .for_each(|part| file.read_at(&mut out, part.start).unwrap());
        start.elapsed().as_secs_f64() * 1e6 / count as f64
    };
    // Other programs need the processor as well.
    let time = |count| (0..3).map(|_| once(count)).fold(f64::INFINITY, f64::min);
    let (few, many) = (time(1000), time(50_000));
    assert!(
        many < 5.0 * few.max(0.2),
        "{few:.2} and {many:.2} microseconds for each"
    );
}
