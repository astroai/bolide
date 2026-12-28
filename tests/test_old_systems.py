"""File systems that cannot do what others can: exchange two names, give a file a second one, share blocks, take room
ahead, or lock a part of a file, servers that copy only some bytes at once, overlays, which do not know what is in
memory, and a Linux whose files get their times in steps. All changes give the same files there, and all reads the same
values."""

import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import test_changes
from bolide import _native

pytestmark = pytest.mark.skipif(
    shutil.which("cc") is None or sys.platform != "linux", reason="needs a C compiler and Linux"
)

SYSTEM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/vfs.h>
#include <time.h>
#include <unistd.h>

#define REAL(name) static __typeof__(name) *real; if (!real) real = dlsym(RTLD_NEXT, #name)

/* The letters in OLD_SYSTEM say what this system lacks. `asked` counts how often somebody has asked for any of it, and
   `past_memory` how often somebody has read or written past the page cache. */
long asked = 0, past_memory = 0;
static int lacks(char what) {
    static const char *all;
    if (!all) all = getenv("OLD_SYSTEM") ? getenv("OLD_SYSTEM") : "";
    for (const char *one = all; *one; one++) if (*one == what) return ++asked;
    return 0;
}

/* With t, files get their times from a clock that goes on in steps of 4 ms, as before Linux 6.13. */
#define STEP 4000000

long syscall(long number, ...) {
    REAL(syscall);
    va_list list;
    va_start(list, number);
    long a[6];
    for (int i = 0; i < 6; i++) a[i] = va_arg(list, long);
    va_end(list);
    if (number == SYS_renameat2 && lacks('r')) return errno = EINVAL, -1;
    if (number == SYS_io_setup && lacks('q')) return errno = ENOSYS, -1;
    /* With o, no file has pages in memory, as on the overlay of a container (cachestat). */
    if (number == 451 && lacks('o')) return memset((void *)a[2], 0, 40), 0;
    if (number == SYS_io_submit) past_memory++;
    if (number == SYS_io_submit && lacks('s')) usleep(30000); /* The page cache is quicker then. */
    long done = real(number, a[0], a[1], a[2], a[3], a[4], a[5]);
    if (number == SYS_fstat && !done && lacks('t')) {
        struct stat *about = (struct stat *)a[1];
        about->st_mtim.tv_nsec -= about->st_mtim.tv_nsec % STEP;
        about->st_ctim.tv_nsec -= about->st_ctim.tv_nsec % STEP;
    }
    return done;
}

int statx(int from, const char *path, int flags, unsigned mask, struct statx *about) {
    REAL(statx);
    int failed = real(from, path, flags, mask, about);
    if (!failed && lacks('t')) {
        about->stx_mtime.tv_nsec -= about->stx_mtime.tv_nsec % STEP;
        about->stx_ctime.tv_nsec -= about->stx_ctime.tv_nsec % STEP;
        about->stx_btime.tv_nsec -= about->stx_btime.tv_nsec % STEP;
    }
    return failed;
}

int clock_gettime(clockid_t clock, struct timespec *time) {
    REAL(clock_gettime);
    int failed = real(clock, time);
    if (!failed && clock == CLOCK_REALTIME_COARSE && lacks('t')) time->tv_nsec -= time->tv_nsec % STEP;
    return failed;
}

int open64(const char *path, int flags, ...) {
    REAL(open64);
    va_list list;
    va_start(list, flags);
    int mode = va_arg(list, int);
    va_end(list);
    if (!strcmp(path, "/proc/sys/kernel/osrelease") && lacks('t')) path = getenv("OLD_RELEASE");
    return real(path, flags, mode);
}

int linkat(int from, const char *a, int to, const char *b, int flags) {
    REAL(linkat);
    return lacks('l') ? (errno = EPERM, -1) : real(from, a, to, b, flags);
}
int link(const char *a, const char *b) { return linkat(AT_FDCWD, a, AT_FDCWD, b, 0); }

int fallocate(int fd, int mode, off_t at, off_t size) {
    REAL(fallocate);
    return lacks('f') ? (errno = EOPNOTSUPP, -1) : real(fd, mode, at, size);
}
int fallocate64(int fd, int mode, off_t at, off_t size) { return fallocate(fd, mode, at, size); }

ssize_t preadv2(int fd, const struct iovec *parts, int count, off_t at, int flags) {
    REAL(preadv2);
    return lacks('p') ? (errno = EOPNOTSUPP, -1) : real(fd, parts, count, at, flags);
}
ssize_t preadv64v2(int fd, const struct iovec *parts, int count, off_t at, int flags) {
    return preadv2(fd, parts, count, at, flags);
}

/* With c, a server copies 5000 bytes, and then none. */
ssize_t copy_file_range(int from, off_t *start, int to, off_t *place, size_t size, unsigned flags) {
    REAL(copy_file_range);
    static long turn = 0;
    if (lacks('c')) {
        if (turn++ % 3 == 2) return errno = EXDEV, -1;
        if (size > 5000) size = 5000;
    }
    return real(from, start, to, place, size, flags);
}

/* With k, a handle cannot have a lock on a part of a file (F_OFD_GETLK and the two behind it). */
int fcntl(int fd, int what, ...) {
    REAL(fcntl);
    va_list list;
    va_start(list, what);
    void *more = va_arg(list, void *);
    va_end(list);
    return what >= 36 && what <= 38 && lacks('k') ? (errno = EINVAL, -1) : real(fd, what, more);
}
int fcntl64(int fd, int what, ...) {
    va_list list;
    va_start(list, what);
    void *more = va_arg(list, void *);
    va_end(list);
    return fcntl(fd, what, more);
}

/* With n, all files are on a server (NFS), and with o, on an overlay. */
int fstatfs(int fd, struct statfs *about) {
    REAL(fstatfs);
    int failed = real(fd, about);
    if (lacks('n')) about->f_type = 0x6969;
    if (lacks('o')) about->f_type = 0x794c7630;
    return failed;
}
int fstatfs64(int fd, struct statfs64 *about) { return fstatfs(fd, (struct statfs *)about); }
"""


def all_changes(folder):
    """What the files have after each change, for every kind of file, and what else gets a name."""
    path, found = folder / "a.fits", {}

    def note(name, file):
        found[name] = hashlib.sha256(test_changes.without_sums(file)).hexdigest()

    for kind in test_changes.KINDS:
        for is_atomic in (False, True):
            for name, change in test_changes.changes(kind).items():
                if is_atomic and name == "pixels":
                    continue
                before, new = test_changes.make(path, kind)
                change(str(path), new, **({"atomic": True} if is_atomic else {}))
                note(f"{kind}, {name}, {is_atomic}", path.read_bytes())
    # Large files take other ways.
    large = np.arange(3_000_000, dtype="i4").reshape(1000, 3000)
    _native.write_file(str(path), [{"data": large}, {"_raw_data": {"N": large[0]}}], replace=True, lasts=True)
    note("large", path.read_bytes())
    _native.assemble_file(str(folder / "parts"), [b"start", (str(path), 5, None), (str(path), 0, 9_000_000)])
    note("parts", (folder / "parts").read_bytes())
    _native.append_rows(str(path), 1, {"N": large[1]}, atomic=True)
    note("a copy that becomes the file", path.read_bytes())
    (folder / "parts").unlink()

    draft, target = folder / "draft", folder / "target"
    things = {"nothing": None, "a file": lambda: target.write_text("old"), "a folder": target.mkdir}
    things |= {"a pipe": lambda: os.mkfifo(target)}
    for (thing, make), replace, lasts in itertools.product(things.items(), (False, True), (False, True)):
        draft.write_text("new")
        if make:
            make()
        try:
            _native.publish_file(draft, target, replace=replace, lasts=lasts)
            error = None
        except OSError as caught:
            error = f"{type(caught).__name__} {Path(caught.filename).name}"
        content = target.read_text() if target.is_file() else [target.is_dir(), target.is_fifo()]
        found[f"{thing}, {replace}, {lasts}"] = [error, content, draft.exists()]
        draft.unlink(missing_ok=True)
        if target.is_dir():
            target.rmdir()
        else:
            target.unlink()
    assert sorted(os.listdir(folder)) == ["a.fits"], "something is left"
    return found


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    folder = tmp_path_factory.mktemp("system")
    (folder / "system.c").write_text(SYSTEM)
    flags = ["-Wall", "-Werror", "-O1", "-shared", "-fPIC"]
    subprocess.run(["cc", *flags, "-o", folder / "system.so", folder / "system.c", "-ldl"], check=True)
    (folder / "osrelease").write_text("5.14.0-611.el9.x86_64\n")
    return folder / "system.so"


@pytest.fixture(scope="module")
def expected(tmp_path_factory):
    found = all_changes(tmp_path_factory.mktemp("new"))
    for thing in ("nothing", "a file"):
        assert found[f"{thing}, True, True"] == [None, "new", False]
    assert found["a file, False, False"] == ["FileExistsError target", "old", True]
    assert found["a folder, True, False"] == ["IsADirectoryError target", [True, False], True]
    assert found["a pipe, True, False"] == ["OSError target", [False, True], True]
    return found


@pytest.mark.parametrize("lacking", ["r", "rl", "f", "k", "c", "cn", "qpf", "rlfcnqpk"])
def test_an_old_system_gives_the_same_files(tmp_path, shim, expected, lacking):
    code = "import ctypes, json, pathlib, sys, test_old_systems as tests\n"
    code += "found = tests.all_changes(pathlib.Path(sys.argv[1]))\n"
    code += "print(json.dumps([found, ctypes.c_long.in_dll(ctypes.CDLL(sys.argv[2]), 'asked').value]))"
    folders = [str(Path(__file__).parent), *sys.path]
    environment = os.environ | {"LD_PRELOAD": str(shim), "OLD_SYSTEM": lacking, "PYTHONPATH": os.pathsep.join(folders)}
    (tmp_path / "files").mkdir()
    program = [sys.executable, "-W", "ignore", "-c", code, tmp_path / "files", shim]
    done = subprocess.run(program, env=environment, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    found, asked = json.loads(done.stdout)
    assert asked or lacking == "c", "nobody has asked for what this system lacks"
    different = [name for name in expected if found.get(name) != expected[name]]
    assert not different, (different, [found.get(name) for name in different][:3])


def test_one_change_at_a_time_on_an_old_system(tmp_path, shim):
    """Where nobody can lock a part of a file, all of it is locked."""
    path = tmp_path / "a.fits"
    _native.write_table(str(path), {"N": np.arange(3)})
    code = "import sys\nimport numpy as np\nfrom bolide import _native\n"
    code += "_native.append_rows(sys.argv[1], 1, {'N': np.arange(1)})"
    environment = os.environ | {"LD_PRELOAD": str(shim), "OLD_SYSTEM": "k", "PYTHONPATH": os.pathsep.join(sys.path)}
    program = [sys.executable, "-W", "ignore", "-P", "-c", code, path]
    with open(path, "rb") as file:
        test_changes.fcntl.flock(file, test_changes.fcntl.LOCK_EX)
        with subprocess.Popen(program, env=environment, stderr=subprocess.PIPE, text=True) as other:
            with pytest.raises(subprocess.TimeoutExpired):
                other.wait(1)
            assert _native.Table(str(path), 1).num_rows == 3
            test_changes.fcntl.flock(file, test_changes.fcntl.LOCK_UN)
            assert other.wait(60) == 0, other.stderr.read()
    assert _native.Table(str(path), 1).num_rows == 4


@pytest.mark.parametrize("lacking", ["s", "n", "qpn", "op"])
def test_an_old_system_reads_the_same(tmp_path, shim, lacking):
    """The tests of files that the page cache does not have, without a queue for reads, or with one that is slow."""
    here = Path(__file__).parent
    environment = os.environ | {"LD_PRELOAD": str(shim), "OLD_SYSTEM": lacking, "PYTHONPATH": os.pathsep.join(sys.path)}
    program = [sys.executable, "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "pythonpath="]
    program += [
        f"--basetemp={tmp_path / 'files'}",
        "-k",
        "tables or GZIP_2 and f4 or without and (i2 or f4)",
        here / "test_cold_files.py",
    ]
    done = subprocess.run(program, env=environment, capture_output=True, text=True, timeout=600, cwd=here.parent)
    assert done.returncode == 0 and "skipped" not in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize(
    "tests",
    [
        "test_changing_files.py and (over or name)",
        "test_changing_files.py and not (over or name)",
        "test_open_images.py",
        "test_image_headers.py",
        "test_open_files.py",
        "test_core.py and (follows or changes or move or kind)",
    ],
)
def test_files_whose_times_go_on_in_steps(tmp_path, shim, tests):
    """Two changes can give a file the same times there."""
    here = Path(__file__).parent
    environment = os.environ | {"LD_PRELOAD": str(shim), "OLD_SYSTEM": "t", "PYTHONPATH": os.pathsep.join(sys.path)}
    environment["OLD_RELEASE"] = str(shim.with_name("osrelease"))
    file, _, names = tests.partition(" and ")
    program = [sys.executable, "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "pythonpath="]
    program += [f"--basetemp={tmp_path / 'files'}", "-k", names or "test", here / file]
    done = subprocess.run(program, env=environment, capture_output=True, text=True, timeout=600, cwd=here.parent)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("lacking", ["", "op"])
def test_what_is_in_memory_comes_from_there(tmp_path, shim, lacking):
    """An overlay says about every file that it is not in memory, so all of them came from the disk again each time."""
    header = f"{'SIMPLE  = T':80}{'BITPIX  = 8':80}{'NAXIS   = 1':80}{'NAXIS1  = 50000000':80}{'END':80}"
    (tmp_path / "large.fits").write_bytes(f"{header:2880}".encode() + bytes(50_002_560))
    code = "import ctypes, sys\nfrom bolide import _native\n"
    code += "for _ in range(5): _native.FitsFile(sys.argv[1]).read_image(0)\n"
    code += "print(ctypes.c_long.in_dll(ctypes.CDLL(sys.argv[2]), 'past_memory').value)"
    environment = os.environ | {"LD_PRELOAD": str(shim), "OLD_SYSTEM": lacking, "PYTHONPATH": os.pathsep.join(sys.path)}
    program = [sys.executable, "-W", "ignore", "-P", "-c", code, tmp_path / "large.fits", shim]
    done = subprocess.run(program, env=environment, capture_output=True, text=True, timeout=600)
    assert (done.returncode, done.stdout) == (0, "0\n"), done.stdout + done.stderr
