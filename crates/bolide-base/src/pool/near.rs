//! Which cores of a machine share a processor and its memory. What one of them has written comes to another one there
//! far sooner than through the connection between two processors.

#[cfg(target_os = "linux")]
use std::ffi::{CStr, CString, c_int, c_void};
use std::ops::RangeInclusive;

#[cfg(target_os = "linux")]
use crate::lock::Once;

/// Cores that are close to each other: those of a processor, or of a part of it with memory of its own.
#[derive(Debug, Default, PartialEq)]
pub struct Group {
    /// The numbers of those that this process may use.
    cores: Vec<usize>,
    /// So many threads have a core for themselves there. The system often counts each core twice.
    pub threads: usize,
}

/// The group of the core that this thread runs on now, with its number, if the machine has several groups.
#[cfg(target_os = "linux")]
pub fn here() -> Option<(usize, &'static Group)> {
    static GROUPS: Once<Vec<Group>> = Once::new();
    let groups = GROUPS.get_or_init(|| {
        let read = |path: &str| std::fs::read_to_string(format!("/sys/devices/system/{path}")).ok();
        groups(read, &allowed().unwrap_or_default())
    });
    if groups.is_empty() {
        return None;
    }
    // SAFETY: this only asks for a number.
    let core = usize::try_from(unsafe { libc::sched_getcpu() }).ok()?;
    groups
        .iter()
        .enumerate()
        .find(|(_, group)| group.cores.binary_search(&core).is_ok())
}

#[cfg(not(target_os = "linux"))]
pub fn here() -> Option<(usize, &'static Group)> {
    None
}

/// All groups of a machine, or none if it has only one. `read` has the text of a file in `/sys/devices/system`.
#[cfg_attr(
    not(any(target_os = "linux", test)),
    expect(dead_code, reason = "only Linux says so")
)]
fn groups(read: impl Fn(&str) -> Option<String>, allowed: &[usize]) -> Vec<Group> {
    let list = |path: &str| read(path).map(|text| numbers(&text)).unwrap_or_default();
    let nodes = list("node/online");
    if nodes.len() < 2 {
        return Vec::new();
    }
    let group = |node: usize| {
        let mut cores = list(&format!("node/node{node}/cpulist"));
        cores.retain(|core| allowed.contains(core));
        let mut twins = cores.first().map_or(Vec::new(), |core| {
            list(&format!("cpu/cpu{core}/topology/thread_siblings_list"))
        });
        twins.retain(|core| allowed.contains(core));
        let threads = cores.len() / twins.len().max(1);
        Group { cores, threads }
    };
    nodes.into_iter().map(group).collect()
}

/// The numbers in a list such as `0-3,8`, or none if it is something else.
fn numbers(list: &str) -> Vec<usize> {
    let range = |part: &str| -> Option<RangeInclusive<usize>> {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        Some(first.parse().ok()?..=last.parse().ok()?)
    };
    let ranges: Option<Vec<_>> = list.trim().split(',').map(range).collect();
    ranges.unwrap_or_default().into_iter().flatten().collect()
}

/// The numbers of the cores that this thread may use.
#[cfg(target_os = "linux")]
fn own() -> Option<Vec<usize>> {
    let mut cores = std::mem::MaybeUninit::<libc::cpu_set_t>::zeroed();
    // SAFETY: the system fills no more than the size that it gets, and all of it is 0 already.
    let cores = unsafe {
        let is_told = libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), cores.as_mut_ptr()) == 0;
        is_told.then(|| cores.assume_init())?
    };
    // SAFETY: the set has so many places.
    let is_in = |core: &usize| unsafe { libc::CPU_ISSET(*core, &cores) };
    Some((0..libc::CPU_SETSIZE as usize).filter(is_in).collect())
}

/// The numbers of the cores that threads may use which this one starts, or None if nobody knows. A new thread gets
/// those of the one that starts it. But if OpenMP binds threads, it does so with the one that loads it too, often the
/// only one that there is, to a single core. That is not meant for others, so they get all cores that OpenMP has found.
#[cfg(target_os = "linux")]
pub fn allowed() -> Option<Vec<usize>> {
    let own = own()?;
    let of_places = |places: Vec<Vec<usize>>| {
        let mut cores = places.concat();
        cores.sort_unstable();
        cores.dedup();
        cores
    };
    let all = of_openmp()
        .into_iter()
        .filter(|places| places.contains(&own))
        .map(of_places);
    // A second OpenMP that came after the first one has only found the core that was left.
    Some(all.max_by_key(Vec::len).unwrap_or(own))
}

#[cfg(not(target_os = "linux"))]
pub fn allowed() -> Option<Vec<usize>> {
    None
}

/// The groups of cores to which OpenMP binds its threads, if somebody has told it to do so. Each OpenMP in this process
/// has its own.
#[cfg(target_os = "linux")]
fn of_openmp() -> Vec<Vec<Vec<usize>>> {
    let names = ["OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY"];
    if names.iter().all(|name| std::env::var_os(name).is_none()) {
        return Vec::new();
    }
    // What everybody sees, and what only those see who know its name. PyTorch for x86-64 shows its OpenMP to all, and
    // PyTorch for ARM does not.
    let hidden = libraries_of_openmp();
    let all = [libc::RTLD_DEFAULT].into_iter().chain(hidden);
    all.filter_map(places).collect()
}

/// The libraries in this process that are an OpenMP by their name, such as `libgomp.so.1`, `libgomp-a34b3233.so.1.0.0`,
/// `libomp.so` and `libiomp5.so`. They stay open, as they are for whoever has loaded them.
#[cfg(target_os = "linux")]
fn libraries_of_openmp() -> Vec<*mut c_void> {
    unsafe extern "C" fn note(library: *mut libc::dl_phdr_info, _: usize, found: *mut c_void) -> c_int {
        // SAFETY: the system describes a library here, whose name ends with a zero if it has one, and it gives back the
        // pointer that it got below.
        let (name, found) = unsafe { ((*library).dlpi_name, &mut *found.cast::<Vec<CString>>()) };
        if !name.is_null() {
            // SAFETY: as above.
            let path = unsafe { CStr::from_ptr(name) };
            let name = path.to_bytes().rsplit(|&byte| byte == b'/').next().unwrap_or_default();
            if ["libgomp", "libomp", "libiomp"]
                .iter()
                .any(|start| name.starts_with(start.as_bytes()))
            {
                found.push(path.to_owned());
            }
        }
        0
    }
    let mut found: Vec<CString> = Vec::new();
    // SAFETY: the function gets a pointer to this list, and nobody calls it later.
    unsafe { libc::dl_iterate_phdr(Some(note), (&raw mut found).cast()) };
    // SAFETY: this loads nothing, so no code of a library runs. It is null for one that has gone since.
    let open = |path: CString| unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD) };
    found
        .into_iter()
        .map(open)
        .filter(|library| !library.is_null())
        .collect()
}

/// The groups of cores that the OpenMP in this library has.
#[cfg(target_os = "linux")]
fn places(library: *mut c_void) -> Option<Vec<Vec<usize>>> {
    let function = |name: &CStr| {
        // SAFETY: this only looks for a name that ends with a zero, in a library that is open.
        let found = unsafe { libc::dlsym(library, name.as_ptr()) };
        (!found.is_null()).then_some(found)
    };
    let count = function(c"omp_get_num_places")?;
    let size = function(c"omp_get_place_num_procs")?;
    let ids = function(c"omp_get_place_proc_ids")?;
    // SAFETY: these are the types that the standard of OpenMP gives to functions of these names.
    let (count, size, ids) = unsafe {
        (
            std::mem::transmute::<*mut c_void, extern "C" fn() -> c_int>(count),
            std::mem::transmute::<*mut c_void, extern "C" fn(c_int) -> c_int>(size),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int, *mut c_int)>(ids),
        )
    };
    let place = |place| {
        let mut cores = vec![0; usize::try_from(size(place)).unwrap_or(0)];
        // SAFETY: there is room for as many numbers as this place has.
        unsafe { ids(place, cores.as_mut_ptr()) };
        let mut cores: Vec<usize> = cores.into_iter().filter_map(|core| core.try_into().ok()).collect();
        cores.sort_unstable();
        cores
    };
    Some((0..count()).map(place).collect())
}

/// Let this thread run only on these cores.
pub fn stay_on(cores: &[usize]) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: a set without cores is all zeros, and only cores that have a place in it are added. Then the system
        // only reads it.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            let has_place = |core: &&usize| **core < libc::CPU_SETSIZE as usize;
            cores
                .iter()
                .filter(has_place)
                .for_each(|&core| libc::CPU_SET(core, &mut set));
            // If this is not allowed, the thread runs where it did before.
            libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cores;
}

impl Group {
    /// Those of these cores that belong to it, and how many threads have one for themselves there.
    pub fn with(&self, allowed: &[usize]) -> (Vec<usize>, usize) {
        let mut cores = self.cores.clone();
        cores.retain(|core| allowed.contains(core));
        let threads = (cores.len() * self.threads).div_ceil(self.cores.len().max(1));
        (cores, threads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_have_numbers_and_ranges() {
        assert_eq!(numbers("0-3,8,10-11\n"), [0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(numbers("7"), [7]);
        for list in ["", "\n", "a", "1-", "3,,4", "0-3 5"] {
            assert_eq!(numbers(list), [0; 0], "{list}");
        }
    }

    #[test]
    fn groups_have_the_cores_of_a_node() {
        // Two processors with four cores each, which the system counts twice, and a node that is only memory.
        let read = |path: &str| {
            let text = match path {
                "node/online" => "0-2",
                "node/node0/cpulist" => "0-3,8-11",
                "node/node1/cpulist" => "4-7,12-15",
                "node/node2/cpulist" => "\n",
                "cpu/cpu0/topology/thread_siblings_list" => "0,8",
                "cpu/cpu5/topology/thread_siblings_list" => "5,13",
                _ => return None,
            };
            Some(text.to_string())
        };
        let group = |cores: &[usize], threads| Group {
            cores: cores.to_vec(),
            threads,
        };
        let allowed = [0, 1, 2, 3, 5, 6, 8, 9, 10, 11];
        assert_eq!(
            groups(read, &allowed),
            [group(&[0, 1, 2, 3, 8, 9, 10, 11], 4), group(&[5, 6], 2), group(&[], 0)]
        );
        // Later, the process may use fewer cores.
        let first = group(&[0, 1, 2, 3, 8, 9, 10, 11], 4);
        for (allowed, cores, threads) in [
            (&[0, 2, 5, 8, 10][..], &[0, 2, 8, 10][..], 2),
            (&[1, 2, 3], &[1, 2, 3], 2),
            (&[5], &[], 0),
        ] {
            assert_eq!(first.with(allowed), (cores.to_vec(), threads));
        }
        assert_eq!(groups(|path| (path == "node/online").then(|| "0".into()), &allowed), []);
        assert_eq!(groups(|_| None, &allowed), []);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_thread_stays_on_some_cores() {
        let all = own().unwrap();
        let some = &all[..all.len().div_ceil(2)];
        std::thread::scope(|scope| {
            scope.spawn(|| {
                stay_on(some);
                assert_eq!(own().unwrap(), some);
            });
        });
        assert_eq!(own().unwrap(), all);
        // It is always the same machine.
        assert_eq!(here().is_some(), here().is_some());
    }
}
