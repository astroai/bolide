//! Memory between two processes: one fills it, the other one uses it and gives it back, and the first one fills it
//! again.
//!
//! The worker of a training loader makes batches for the main process. New memory for each of them takes longer than to
//! read the pixels, because the system sets every page to 0 first. So a [`Block`] stays with the worker, and the main
//! process counts in it how often it has given it back.
//!
//! The other process opens a block through `/proc` and needs no connection to this one for that. Not every system lets
//! it. So there is no [`room`] until another process has answered a [`knock`].
//!
//! Only one of them has the numbers at a time. A block that was [sent](Block::send) is not filled again before it is
//! back, and it only comes back when the other process has dropped the [`Loan`]. After that, other numbers are in it.
//! So each sending has a number, and nobody can open the same one twice. If either process forks while it has the
//! numbers, its child has them as well, for as long as it wants. So nobody fills such a block again.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use crate::lock::{Lock, at_fork, process};
use crate::{Error, Result, at_load, memory};

/// The numbers begin so many bytes behind the [`Head`], which is at the beginning of a block.
const HEAD: usize = 4096;
/// A block waits at least for so long until somebody needs it again, and no longer than twice the time.
const WHILE: Duration = Duration::from_millis(if cfg!(test) { 300 } else { 5000 });
/// Each block needs a file that stays open. Above this number, those go that the other process has already.
const MOST: usize = 64;
/// The blocks that wait take no more than those that somebody has, or than this.
const MOST_WAITING: usize = 64 << 20;
/// Nobody gets a block that is so many times larger than what they need, unless it is small.
const TOO_LARGE: usize = 4;
const SMALL: usize = 256 << 10;
/// Whoever has not answered so many knocks never will.
const KNOCKS: u32 = 100;

/// What both processes know of a block.
#[repr(C)]
struct Head {
    /// Each block has another one, so that nobody can take another file for it.
    name: [AtomicU64; 2],
    /// How often it has arrived at another process, and how often that has given it back.
    arrived: AtomicU32,
    back: AtomicU32,
    /// A child process may still use the numbers.
    is_over: AtomicU32,
    /// The last sending that somebody has opened, counted from 1, among all whose numbers have the same place here. The
    /// rest of the page is for them. Those of one block arrive nearly in the order in which they were sent, so a later
    /// one with the same place never comes first.
    opened: [AtomicU32; SENDINGS],
}

const SENDINGS: usize = 1000;
const _: () = assert!(size_of::<Head>() <= HEAD);

impl Head {
    /// Whether this sending has not been opened before. Now it has.
    // The newest Rust calls it `try_update`, which older ones do not know.
    #[allow(deprecated)]
    fn open(&self, sending: u32) -> bool {
        let now = sending.wrapping_add(1);
        // The count begins again at some time.
        let is_later = |last: u32| (now.wrapping_sub(last) as i32 > 0).then_some(now);
        let last = &self.opened[sending as usize % SENDINGS];
        last.fetch_update(Ordering::Relaxed, Ordering::Relaxed, is_later)
            .is_ok()
    }
}

/// All of a block in the memory of this process.
struct Map {
    start: NonNull<u8>,
    /// Without the head.
    size: usize,
}

// SAFETY: a `Map` owns the addresses, and says nothing about who may use what is there.
unsafe impl Send for Map {}
// SAFETY: as above.
unsafe impl Sync for Map {}

impl Map {
    fn of(file: &File, size: usize) -> io::Result<Map> {
        let (all, access) = (HEAD + size, libc::PROT_READ | libc::PROT_WRITE);
        // SAFETY: the system looks for a place where nothing is yet.
        let start = unsafe { libc::mmap(std::ptr::null_mut(), all, access, libc::MAP_SHARED, file.as_raw_fd(), 0) };
        match NonNull::new(start.cast::<u8>()) {
            Some(place) if start != libc::MAP_FAILED => Ok(Map { start: place, size }),
            _ => Err(io::Error::last_os_error()),
        }
    }

    fn head(&self) -> &Head {
        // SAFETY: a page begins there, the head has room in it, and everybody uses it as atomic numbers.
        unsafe { self.start.cast().as_ref() }
    }

    fn place(&self) -> Place {
        Place(self.start.cast().as_ptr())
    }

    fn numbers(&self) -> NonNull<[u8]> {
        // SAFETY: the map has so many more bytes.
        NonNull::slice_from_raw_parts(unsafe { self.start.add(HEAD) }, self.size)
    }

    /// Whether those that this process forks from now on have it as well.
    fn goes_to_children(&self, goes: bool) {
        let advice = if goes { libc::MADV_DOFORK } else { libc::MADV_DONTFORK };
        // SAFETY: the addresses are those of the map.
        unsafe { libc::madvise(self.start.as_ptr().cast(), HEAD + self.size, advice) };
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: `of` got it from the system, and nobody uses it any more.
        unsafe { libc::munmap(self.start.as_ptr().cast(), HEAD + self.size) };
    }
}

/// Memory of this process that another one can open.
pub struct Block {
    map: Map,
    file: File,
    name: [u64; 2],
    sent: AtomicU32,
    /// Whether somebody has had it since [`watch`] looked last.
    is_fresh: AtomicBool,
}

impl Block {
    fn new(size: usize) -> io::Result<Block> {
        let file = file(HEAD + size)?;
        let map = Map::of(&file, size)?;
        // A child of this process has no use for it, unless somebody has the numbers when it begins.
        map.goes_to_children(false);
        let name = [random()?, random()?];
        for (place, name) in map.head().name.iter().zip(name) {
            place.store(name, Ordering::Relaxed);
        }
        Ok(Block {
            map,
            file,
            name,
            sent: AtomicU32::new(0),
            is_fresh: AtomicBool::new(true),
        })
    }

    /// Where the numbers are in this process.
    pub fn numbers(&self) -> NonNull<[u8]> {
        self.map.numbers()
    }

    /// Let another process have the numbers, which finds them once with this token. Nobody here may write to them any
    /// more.
    pub fn send(&self) -> Token {
        let sending = self.sent.fetch_add(1, Ordering::Relaxed);
        Token {
            process: std::process::id(),
            sending,
            file: self.file.as_raw_fd() as u64,
            size: self.map.size as u64,
            name: self.name,
        }
    }

    /// Whether nobody here has it, and every process to which it was sent has opened it. Then nobody needs the file of
    /// this one any more.
    fn has_left(this: &mut Arc<Block>) -> bool {
        let Some(block) = Arc::get_mut(this) else { return false };
        block.map.head().arrived.load(Ordering::Acquire) == *block.sent.get_mut()
    }

    /// Whether nobody has the numbers any more, neither here nor there, so that it can be filled again.
    fn is_free(this: &mut Arc<Block>) -> bool {
        let Some(block) = Arc::get_mut(this) else { return false };
        let head = block.map.head();
        // Whoever forks says so before the numbers can come back, so this has to look in the other order.
        head.back.load(Ordering::Acquire) == *block.sent.get_mut() && head.is_over.load(Ordering::Acquire) == 0
    }

    fn is_over(&self) -> bool {
        self.map.head().is_over.load(Ordering::Acquire) != 0
    }
}

/// A file in memory that has this size for ever, so that nobody can take away what another process is reading.
fn file(size: usize) -> io::Result<File> {
    // Since Linux 6.3, the system wants to hear that nobody will run it as a program. Older ones do not know this.
    const NO_PROGRAM: libc::c_uint = 8;
    let make = |more| {
        let flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING | more;
        // SAFETY: the name is a string that ends with 0.
        match unsafe { libc::memfd_create(c"bolide".as_ptr(), flags) } {
            // SAFETY: the file is new, and nobody else has it.
            number @ 0.. => Ok(unsafe { File::from_raw_fd(number) }),
            _ => Err(io::Error::last_os_error()),
        }
    };
    let file = make(NO_PROGRAM).or_else(|_| make(0))?;
    file.set_len(size as u64)?;
    let seals = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
    // SAFETY: this only changes the file.
    match unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } {
        0 => Ok(file),
        _ => Err(io::Error::last_os_error()),
    }
}

fn random() -> io::Result<u64> {
    let mut bytes = [0; 8];
    // SAFETY: there is room for so many bytes.
    let count = unsafe { libc::getrandom(bytes.as_mut_ptr().cast(), bytes.len(), 0) };
    if count as usize == bytes.len() {
        Ok(u64::from_ne_bytes(bytes))
    } else {
        Err(io::Error::last_os_error())
    }
}

/// The blocks of this process, with that at the end which was used last.
struct Ours {
    process: u32,
    blocks: Vec<Arc<Block>>,
    /// An empty block that asks whether another process can open it, and how often it was sent.
    knock: Option<Arc<Block>>,
    is_answered: bool,
    /// Whether a thread sees to it that blocks go for which nobody comes.
    is_watched: bool,
}

static OURS: Lock<Ours> = Lock::new(Ours::new());

impl Default for Ours {
    fn default() -> Ours {
        Ours::new()
    }
}

impl Ours {
    const fn new() -> Ours {
        Ours {
            process: 0,
            blocks: Vec::new(),
            knock: None,
            is_answered: false,
            is_watched: false,
        }
    }

    /// Begin anew in a child process. The blocks of the parent are not in its memory.
    fn check(&mut self) {
        if self.process != process() {
            std::mem::forget(std::mem::take(self));
            self.process = process();
        }
    }

    fn is_answered(&mut self) -> bool {
        self.check();
        let is_open = |knock: &Arc<Block>| knock.map.head().arrived.load(Ordering::Acquire) > 0;
        self.is_answered = self.is_answered || self.knock.as_ref().is_some_and(is_open);
        self.is_answered
    }

    /// The smallest free block that has so much room.
    fn take(&mut self, size: usize) -> Option<Arc<Block>> {
        let most = size.saturating_mul(TOO_LARGE).max(SMALL);
        let mut best: Option<usize> = None;
        for i in 0..self.blocks.len() {
            let has = self.blocks[i].map.size;
            let is_better = best.is_none_or(|best| has <= self.blocks[best].map.size);
            if is_better && (size..=most).contains(&has) && Block::is_free(&mut self.blocks[i]) {
                best = Some(i);
            }
        }
        let block = self.blocks.remove(best?);
        block.is_fresh.store(true, Ordering::Relaxed);
        self.blocks.push(block.clone());
        Some(block)
    }

    /// Add a new one. Those that have to go for it are for the caller to drop, once the lock is open again.
    fn add(&mut self, new: Arc<Block>) -> Vec<Arc<Block>> {
        let mut old: Vec<_> = self
            .blocks
            .extract_if(.., |block| block.is_over() && Block::has_left(block))
            .collect();
        let size = |block: &Arc<Block>| block.map.size;
        let (mut free, mut used) = (0, size(&new));
        for block in &mut self.blocks {
            *(if Block::is_free(block) { &mut free } else { &mut used }) += size(block);
        }
        let most = used.max(MOST_WAITING);
        let mut count = self.blocks.len();
        old.extend(self.blocks.extract_if(.., |block| {
            let goes = (count >= MOST || free > most) && Block::is_free(block);
            if goes {
                (count, free) = (count - 1, free - size(block));
            }
            goes
        }));
        old.extend(self.blocks.extract_if(.., |block| {
            let goes = count >= MOST && Block::has_left(block);
            count -= usize::from(goes);
            goes
        }));
        self.blocks.push(new);
        old
    }
}

/// Room for so many bytes that another process can have later without a copy. What is in it can be anything. It is None
/// as long as nobody has answered a [`knock`], if the system has no such memory, and if no memory is
/// [kept](crate::memory::keep).
pub fn room(size: usize) -> Option<Arc<Block>> {
    see_forks();
    {
        let mut ours = OURS.lock();
        if !ours.is_answered() || memory::kept() == 0 {
            return None;
        }
        if let Some(block) = ours.take(size) {
            return Some(block);
        }
    }
    // Sizes that differ a little should fit the next time. What nobody writes to takes no memory.
    let step = (size / 8).next_power_of_two().max(HEAD);
    let block = Arc::new(Block::new(size.checked_next_multiple_of(step)?).ok()?);
    let (old, is_watched) = {
        let mut ours = OURS.lock();
        ours.check();
        let old = ours.add(block.clone());
        (old, std::mem::replace(&mut ours.is_watched, true))
    };
    drop(old);
    if !is_watched {
        let watcher = thread::Builder::new().name("bolide-between".into()).stack_size(1 << 16);
        if watcher.spawn(watch).is_err() {
            OURS.lock().is_watched = false;
        }
    }
    Some(block)
}

/// The block of this process that has these bytes, and where they begin in it.
pub fn find(start: *const u8, size: usize) -> Option<(Arc<Block>, usize)> {
    let mut ours = OURS.lock();
    ours.check();
    ours.blocks.iter().find_map(|block| {
        let at = start.addr().checked_sub(block.numbers().cast::<u8>().addr().get())?;
        (at.checked_add(size)? <= block.map.size).then(|| (block.clone(), at))
    })
}

/// Whether another process has opened a block of this one.
pub fn is_answered() -> bool {
    OURS.lock().is_answered()
}

/// Asks whoever gets this token whether they can open a block of this process: [`Token::open`] is the answer. It is
/// None if somebody has answered already, and if nobody ever does.
pub fn knock() -> Option<Token> {
    let known = {
        let mut ours = OURS.lock();
        if ours.is_answered() {
            return None;
        }
        ours.knock.clone()
    };
    let knock = match known {
        Some(knock) => knock,
        None => {
            let new = Arc::new(Block::new(0).ok()?);
            OURS.lock().knock.get_or_insert(new).clone()
        }
    };
    (knock.sent.load(Ordering::Relaxed) < KNOCKS).then(|| knock.send())
}

/// Give back the blocks that nobody has.
pub fn clear() {
    let old: Vec<_> = {
        let mut ours = OURS.lock();
        ours.check();
        ours.blocks.extract_if(.., Block::is_free).collect()
    };
    drop(old);
}

/// Give back the blocks for which nobody has come for a while. This thread ends when there are none left.
fn watch() {
    loop {
        thread::sleep(WHILE);
        let (old, goes_on) = {
            let mut ours = OURS.lock();
            let old: Vec<_> = ours
                .blocks
                .extract_if(.., |block| {
                    let is_done = Block::is_free(block) || block.is_over() && Block::has_left(block);
                    is_done && !block.is_fresh.swap(false, Ordering::Relaxed)
                })
                .collect();
            ours.is_watched = !ours.blocks.is_empty();
            (old, ours.is_watched)
        };
        drop(old);
        if !goes_on {
            return;
        }
    }
}

/// How another process finds a block, once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    process: u32,
    /// How often the block had been sent before.
    sending: u32,
    file: u64,
    size: u64,
    name: [u64; 2],
}

impl From<Token> for [u64; 5] {
    fn from(token: Token) -> [u64; 5] {
        let Token {
            process,
            sending,
            file,
            size,
            name: [first, second],
        } = token;
        let both = u64::from(sending) << 32 | u64::from(process);
        [both, file, size, first, second]
    }
}

impl From<[u64; 5]> for Token {
    fn from([both, file, size, first, second]: [u64; 5]) -> Token {
        Token {
            process: both as u32,
            sending: (both >> 32) as u32,
            file,
            size,
            name: [first, second],
        }
    }
}

/// The numbers of another process. It gets them back when this is dropped.
pub struct Loan {
    map: Map,
    process: u32,
}

/// Where a block of another process is.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Place(*const Head);

// SAFETY: this is only an address.
unsafe impl Send for Place {}

/// Those that this process has now.
static HERE: Lock<Vec<Place>> = Lock::new(Vec::new());

impl Token {
    /// The numbers, for the first one who asks. After that it is an error, because the block can have other ones in it.
    pub fn open(self) -> Result<Loan> {
        see_forks();
        let failed = |error: io::Error| {
            let text = "the memory of another process cannot be opened";
            Error::File(format!("{text}: {error}"))
        };
        let is_other = || Error::File("this is not the memory that another process has sent".into());
        let path = format!("/proc/{}/fd/{}", self.process, self.file);
        let file = OpenOptions::new().read(true).write(true).open(path).map_err(failed)?;
        let size = file.metadata().map_err(failed)?.len();
        let size = usize::try_from(size).ok().and_then(|size| size.checked_sub(HEAD));
        let size = size.filter(|&size| size as u64 == self.size).ok_or_else(is_other)?;
        let map = Map::of(&file, size).map_err(failed)?;
        let head = map.head();
        if head
            .name
            .iter()
            .zip(self.name)
            .any(|(name, known)| name.load(Ordering::Relaxed) != known)
        {
            return Err(is_other());
        }
        if !head.open(self.sending) {
            let text = "a message of another process can be read only once, and somebody has read this one before";
            return Err(Error::File(text.into()));
        }
        HERE.lock().push(map.place());
        head.arrived.fetch_add(1, Ordering::Release);
        let process = process();
        Ok(Loan { map, process })
    }
}

impl Loan {
    /// Where the numbers are in this process.
    pub fn numbers(&self) -> NonNull<[u8]> {
        self.map.numbers()
    }
}

impl Drop for Loan {
    fn drop(&mut self) {
        {
            let mut here = HERE.lock();
            if let Some(at) = here.iter().position(|&place| place == self.map.place()) {
                here.swap_remove(at);
            }
        }
        // A child process has only a copy of the loan.
        if self.process == process() {
            self.map.head().back.fetch_add(1, Ordering::Release);
        }
    }
}

/// From now on, no block is filled again whose numbers a child process has as well.
extern "C" fn see_forks() {
    static IS_KNOWN: AtomicBool = AtomicBool::new(false);
    at_fork(&IS_KNOWN, Some(keep), None);
}
at_load!(see_forks);

/// Before a fork: the child process gets all numbers that somebody has here now, and nobody knows for how long it needs
/// them. It may be called twice.
extern "C" fn keep() {
    for place in HERE.lock().iter() {
        // SAFETY: a loan is in the list for as long as it is in memory.
        unsafe { &*place.0 }.is_over.store(1, Ordering::Release);
    }
    let ours = OURS.lock();
    // Those of the parent of this process are not in its memory.
    if ours.process == process() {
        for block in ours.blocks.iter().filter(|block| Arc::strong_count(block) > 1) {
            block.map.head().is_over.store(1, Ordering::Release);
            block.map.goes_to_children(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lock::tests::holds_in_a_child;

    /// All tests share the blocks of the process.
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn alone() -> std::sync::MutexGuard<'static, ()> {
        let alone = ALONE.lock().unwrap_or_else(|failed| failed.into_inner());
        if let Some(token) = knock() {
            assert!(room(10).is_none());
            token.open().unwrap();
        }
        clear();
        alone
    }

    #[allow(clippy::mut_from_ref)]
    fn fill(block: &Block, number: u8) {
        // SAFETY: only the test has the block, and it is not away.
        unsafe { &mut *block.numbers().as_ptr() }.fill(number);
    }

    fn has(loan: &Loan, number: u8) -> bool {
        // SAFETY: nobody writes to a block that is away.
        unsafe { loan.numbers().as_ref() }.iter().all(|&byte| byte == number)
    }

    fn place(block: &Block) -> usize {
        block.numbers().cast::<u8>().addr().get()
    }

    /// Whether the block at this place can be filled again.
    fn is_back(start: usize) -> bool {
        let mut ours = OURS.lock();
        let block = ours.blocks.iter_mut().find(|block| place(block) == start);
        block.is_some_and(Block::is_free)
    }

    #[test]
    fn a_block_is_filled_again_once_it_is_back() {
        let _alone = alone();
        let block = room(100_000).unwrap();
        assert!(block.numbers().len() >= 100_000 && place(&block).is_multiple_of(HEAD));
        fill(&block, 1);
        let (first, loan) = (place(&block), block.send().open().unwrap());
        assert!(has(&loan, 1) && loan.numbers().cast::<u8>().addr().get() != first);
        // Somebody here has it, somebody there has it, and nobody has it.
        assert!(!is_back(first));
        drop(block);
        assert!(!is_back(first));
        let other = room(100_000).unwrap();
        assert_ne!(place(&other), first);
        fill(&other, 2);
        assert!(has(&loan, 1));
        drop(loan);
        assert!(is_back(first));
        assert_eq!(place(&room(100_000).unwrap()), first);
        drop(other);
        // The smallest that is large enough, and none that is far too large.
        clear();
        let blocks = [8, 1, 2].map(|times| room(times * SMALL).unwrap());
        let [large, small, middle] = blocks.map(|block| place(&block));
        let place_for = |size| place(&room(size).unwrap());
        assert_eq!(
            [1, SMALL, SMALL + 1, 2 * SMALL].map(place_for),
            [small, small, middle, middle]
        );
        assert_eq!(place_for(2 * SMALL + 1), large);
        let used = [SMALL, 2 * SMALL].map(|size| room(size).unwrap());
        assert_ne!(place_for(SMALL), large);
        assert_eq!(place_for(8 * SMALL), large);
        drop(used);
        // One that was sent twice has to come back twice.
        let block = room(100_000).unwrap();
        let first = place(&block);
        let loans = [block.send().open().unwrap(), block.send().open().unwrap()];
        drop(block);
        for loan in loans {
            assert!(!is_back(first));
            drop(loan);
        }
        assert!(is_back(first));
        clear();
        assert!(OURS.lock().blocks.is_empty());
    }

    #[test]
    fn each_sending_can_be_opened_once() {
        let _alone = alone();
        let block = room(5000).unwrap();
        let start = place(&block);
        let tokens = [(); 3].map(|()| block.send());
        drop(block);
        // They can arrive in any order.
        for token in [tokens[1], tokens[0], tokens[2]] {
            assert!(!is_back(start));
            assert_eq!(Token::from(<[u64; 5]>::from(token)), token);
            let loan = token.open().unwrap();
            assert!(token.open().is_err());
            drop(loan);
            let error = token.open().err().unwrap().to_string();
            assert!(error.contains("only once"), "{error}");
        }
        // Those who came in vain do not count.
        assert!(is_back(start));
        let block = room(5000).unwrap();
        assert_eq!(place(&block), start);
        // Also after the count has begun again.
        let count = SENDINGS as u32;
        let before = 0u32.wrapping_sub(count);
        block.sent.store(before, Ordering::Relaxed);
        let opened = &block.map.head().opened;
        opened.iter().for_each(|last| last.store(before, Ordering::Relaxed));
        for _ in 0..2 * count {
            let token = block.send();
            assert!(token.open().is_ok() && token.open().is_err());
        }
        drop(block);
        // This one says that it was sent far more often than it was.
        OURS.lock().blocks.clear();
    }

    #[test]
    fn a_block_that_was_sent_and_never_opened_is_not_filled_again() {
        let _alone = alone();
        let block = room(5000).unwrap();
        let (first, token) = (place(&block), block.send());
        fill(&block, 7);
        drop(block);
        let others: Vec<_> = (0..2 * MOST).map(|_| room(5000).unwrap()).collect();
        assert!(others.iter().all(|other| place(other) != first));
        others.iter().for_each(|other| fill(other, 8));
        drop(others);
        clear();
        // It has to stay for as long as somebody can come for it.
        assert!(has(&token.open().unwrap(), 7));
        clear();
        assert!(token.open().is_err());
    }

    #[test]
    fn somebody_who_keeps_everything_gets_new_blocks() {
        let _alone = alone();
        let count = 3 * MOST;
        let loans: Vec<_> = (0..count)
            .map(|i| {
                let block = room(10_000).unwrap();
                fill(&block, i as u8);
                block.send().open().unwrap()
            })
            .collect();
        // Files stay open for no more than this.
        assert!(OURS.lock().blocks.len() <= MOST);
        assert!(loans.iter().enumerate().all(|(i, loan)| has(loan, i as u8)));
        drop(loans);
        clear();
    }

    #[test]
    fn blocks_that_wait_take_no_more_than_those_in_use() {
        let _alone = alone();
        let size = MOST_WAITING / 2;
        let bytes = || OURS.lock().blocks.iter().map(|block| block.map.size).sum::<usize>();
        drop([(); 4].map(|()| room(size).unwrap()));
        assert_eq!(bytes(), 4 * size);
        // None of these fits. What is new counts as used.
        let block = room(8 * size).unwrap();
        assert_eq!(bytes(), 12 * size);
        drop(block);
        let block = room(1).unwrap();
        assert!(bytes() <= 2 * size + block.map.size);
        drop(block);
        clear();
    }

    #[test]
    fn blocks_go_if_nobody_comes_for_a_while() {
        let _alone = alone();
        let (free, used, away) = (room(5000).unwrap(), room(5000).unwrap(), room(5000).unwrap());
        let loan = away.send().open().unwrap();
        let places = [&free, &used, &away].map(|block| block.map.place());
        drop((free, away));
        thread::sleep(3 * WHILE);
        let are_there = places.map(|place| OURS.lock().blocks.iter().any(|block| block.map.place() == place));
        // If another test forks meanwhile, the child has the loan as well. Nobody fills that block again, so it goes.
        let is_over = loan.map.head().is_over.load(Ordering::Acquire) != 0;
        assert!(are_there == [false, true, true] || is_over && are_there == [false, true, false]);
        drop((used, loan));
        thread::sleep(3 * WHILE);
        let ours = OURS.lock();
        assert!(ours.blocks.is_empty() && !ours.is_watched);
    }

    #[test]
    fn a_child_process_keeps_the_numbers() {
        let _alone = alone();
        let (block, other) = (room(5000).unwrap(), room(5000).unwrap());
        fill(&block, 3);
        let (first, second) = (place(&block), place(&other));
        let loan = block.send().open().unwrap();
        drop((block, other));
        let mut pipe = [0; 2];
        // SAFETY: the child only looks at its memory and ends. The parent waits for it.
        unsafe {
            assert_eq!(libc::pipe(pipe.as_mut_ptr()), 0);
            let child = libc::fork();
            if child == 0 {
                // It also ends if the test fails.
                libc::close(pipe[1]);
                let mut byte = 0u8;
                libc::read(pipe[0], (&raw mut byte).cast(), 1);
                let is_right = has(&loan, 3);
                // A copy of the loan gives nothing back.
                drop(loan);
                libc::_exit(is_right.into());
            }
            drop(loan);
            // The other one was not away when the child began.
            assert!(!is_back(first) && is_back(second));
            let blocks = [(); 3].map(|()| room(5000).unwrap());
            blocks.iter().for_each(|block| fill(block, 4));
            assert_eq!(libc::write(pipe[1], [1u8].as_ptr().cast(), 1), 1);
            let mut status = 0;
            libc::waitpid(child, &mut status, 0);
            assert_eq!(libc::WEXITSTATUS(status), 1);
            assert_eq!(pipe.map(|end| libc::close(end)), [0; 2]);
        }
        clear();
    }

    #[test]
    fn a_child_process_has_the_numbers_that_somebody_had_here() {
        let _alone = alone();
        let (block, other) = (room(5000).unwrap(), room(5000).unwrap());
        fill(&block, 3);
        let (first, second) = (block.name, other.name);
        drop(other);
        // SAFETY: nobody writes to it now.
        let is_right = || unsafe { block.numbers().as_ref() }.iter().all(|&byte| byte == 3);
        assert!(holds_in_a_child(is_right));
        // It could still have them, so nobody fills this block again. It can go to another process even so.
        let loan = block.send().open().unwrap();
        drop(block);
        let blocks = [(); 3].map(|()| room(5000).unwrap());
        assert!(blocks.iter().all(|block| block.name != first) && blocks.iter().any(|block| block.name == second));
        assert!(has(&loan, 3));
        drop((blocks, loan));
        assert!((0..5).all(|_| room(5000).unwrap().name != first));
        clear();
    }

    #[test]
    fn a_block_stays_until_nobody_here_needs_it() {
        let _alone = alone();
        let block = room(5000).unwrap();
        fill(&block, 5);
        // It is with somebody else when that process forks.
        let loan = block.send().open().unwrap();
        assert!(holds_in_a_child(|| has(&loan, 5)));
        drop(loan);
        assert!(block.is_over());
        // Whoever has it here can send it once more, although others need room meanwhile.
        let (found, _) = find(block.numbers().cast().as_ptr(), 5000).unwrap();
        drop(block);
        let others = [(); 3].map(|()| room(5000).unwrap());
        let token = found.send();
        drop(found);
        drop(room(5000));
        assert!(has(&token.open().unwrap(), 5));
        drop(others);
        clear();
    }

    #[test]
    fn another_process_opens_blocks_and_gives_them_back() {
        let _alone = alone();
        let mut down = [0; 2];
        let mut up = [0; 2];
        const ROUNDS: u64 = 500;
        // SAFETY: the child uses only pipes and system calls, and ends. The parent waits for it.
        unsafe {
            assert_eq!(libc::pipe(down.as_mut_ptr()) | libc::pipe(up.as_mut_ptr()), 0);
            let child = libc::fork();
            if child == 0 {
                let mut words = [0u64; 5];
                let mut is_right = true;
                for i in 0..ROUNDS {
                    let count = libc::read(down[0], words.as_mut_ptr().cast(), 40);
                    let loan = Token::from(words).open();
                    is_right &= count == 40 && loan.as_ref().is_ok_and(|loan| has(loan, i as u8));
                    drop(loan);
                    libc::write(up[1], (&raw const is_right).cast(), 1);
                }
                libc::_exit(is_right.into());
            }
            let mut places = Vec::new();
            for i in 0..ROUNDS {
                let block = room(20_000).unwrap();
                fill(&block, i as u8);
                places.push(place(&block));
                let words = <[u64; 5]>::from(block.send());
                drop(block);
                assert_eq!(libc::write(down[1], words.as_ptr().cast(), 40), 40);
                let mut byte = 0u8;
                assert_eq!(libc::read(up[0], (&raw mut byte).cast(), 1), 1);
            }
            places.sort_unstable();
            places.dedup();
            assert_eq!(places.len(), 1);
            let mut status = 0;
            libc::waitpid(child, &mut status, 0);
            assert_eq!(libc::WEXITSTATUS(status), 1);
            assert_eq!([down, up].map(|ends| ends.map(|end| libc::close(end))), [[0; 2]; 2]);
        }
        clear();
    }

    #[test]
    fn nobody_takes_another_file_for_a_block() {
        let _alone = alone();
        let block = room(5000).unwrap();
        let token = block.send();
        let words = <[u64; 5]>::from(token);
        assert_eq!(Token::from(words), token);
        for (i, wrong) in [(0, u64::MAX), (1, 1 << 40), (2, 1), (2, u64::MAX), (3, 5), (4, 5)] {
            let mut words = words;
            words[i] = wrong;
            assert!(Token::from(words).open().is_err());
        }
        let other = file(HEAD + block.map.size).unwrap();
        let mut words = words;
        words[1] = other.as_raw_fd() as u64;
        assert!(Token::from(words).open().is_err());
        // Nobody can make it shorter either.
        assert!(block.file.set_len(10).is_err());
        drop(token.open().unwrap());
        drop(block);
        clear();
    }
}
