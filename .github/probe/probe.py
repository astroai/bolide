"""What a system says about a file while another thread writes much of it with one call."""
import ctypes, fcntl, os, struct, threading, time

SIZE = 256 << 20
path = "/tmp/probe.bin"
with open(path, "wb") as f:
    f.write(bytes(SIZE))
w = os.open(path, os.O_WRONLY)
r = os.open(path, os.O_RDONLY)
libc = ctypes.CDLL(None, use_errno=True)
now = time.perf_counter


def write(value, state):
    data = bytes([value]) * SIZE
    state["wall0"], state["start"] = time.time_ns(), now()
    n = os.pwrite(w, data, 0)
    state["end"], state["wall1"], state["n"] = now(), time.time_ns(), n


def one(value, look, pause=0.0):
    state, seen = {}, []
    before = os.fstat(r)
    t = threading.Thread(target=write, args=(value, state))
    t.start()
    while t.is_alive():
        a = now()
        said = look()
        seen.append((a, now(), said))
        if pause:
            time.sleep(pause)
    t.join()
    after = os.fstat(r)
    return state, seen, before, after


def times():
    s = os.fstat(r)
    return s.st_mtime_ns, s.st_ctime_ns, os.pread(r, 1, 0)[0], os.pread(r, 1, SIZE // 2)[0], os.pread(r, 1, SIZE - 1)[0]


for value in (1, 2, 3):
    time.sleep(1)
    state, seen, before, after = one(value, times)
    took = (state["end"] - state["start"]) * 1e3
    print(f"\nwrite {value}: {took:.1f} ms, {state['n']} bytes, {len(seen)} looks")
    print("  mtime after - start of write: %.3f ms, end: %.3f ms" % ((after.st_mtime_ns - state["wall0"]) / 1e6, (after.st_mtime_ns - state["wall1"]) / 1e6))
    print("  ctime after - start of write: %.3f ms, end: %.3f ms" % ((after.st_ctime_ns - state["wall0"]) / 1e6, (after.st_ctime_ns - state["wall1"]) / 1e6))
    last = None
    for a, b, said in seen:
        if said != last:
            m, c, *bytes_ = said
            print("  at %.3f..%.3f ms: mtime %+.3f, ctime %+.3f, bytes %s" % ((a - state["start"]) * 1e3, (b - state["start"]) * 1e3, (m - state["wall0"]) / 1e6, (c - state["wall0"]) / 1e6, bytes_))
            last = said


def try_(f):
    def go():
        try:
            return f()
        except OSError as e:
            return f"errno {e.errno}"
    return go


page = (ctypes.c_char * 1)()
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
shown = libc.mmap(None, 1 << 14, 1, 1, r, SIZE - (1 << 14))
locks = {
    "nothing": lambda: 0,
    "open": lambda: os.close(os.open(path, os.O_RDONLY)),
    "pread behind the end": lambda: os.pread(r, 1, (1 << 63) - 4096),
    "pread at the end": lambda: os.pread(r, 1, SIZE),
    "pread first byte": lambda: os.pread(r, 1, 0),
    "pread last byte": lambda: os.pread(r, 1, SIZE - 1),
    "pread of the last 1 MB": lambda: len(os.pread(r, 1 << 20, SIZE - (1 << 20))),
    "SEEK_DATA 0": lambda: os.lseek(r, 0, os.SEEK_DATA),
    "SEEK_HOLE 0": lambda: os.lseek(r, 0, os.SEEK_HOLE),
    "SEEK_DATA end": lambda: os.lseek(r, SIZE - 1, os.SEEK_DATA),
    "SEEK_DATA behind": lambda: os.lseek(r, (1 << 63) - 1, os.SEEK_DATA),
    "msync async of a map": lambda: libc.msync(shown, 1 << 14, 1),
    "msync sync of a map": lambda: libc.msync(shown, 1 << 14, 16),
    "fsync": lambda: os.fsync(r),
}
if hasattr(fcntl, "F_NOCACHE"):
    locks["F_BARRIERFSYNC"] = lambda: fcntl.fcntl(r, 85)
    locks["F_LOG2PHYS_EXT"] = lambda: fcntl.fcntl(r, 65, struct.pack("=Iqq", 0, 4096, 0))[:4]
    locks["F_RDADVISE"] = lambda: fcntl.fcntl(r, 44, struct.pack("=qi", 0, 4096))[:1]
    locks["fchmod with the same"] = lambda: os.fchmod(r, os.fstat(r).st_mode & 0o777)
    locks["fgetxattr"] = lambda: libc.fgetxattr(r, b"user.none", None, ctypes.c_size_t(0), 0, 0)
    locks["F_GETPATH"] = lambda: len(fcntl.fcntl(r, 50, bytes(1024)))
    other = os.open(path, os.O_RDONLY)
    fcntl.fcntl(other, fcntl.F_NOCACHE, 1)
    locks["pread without the cache, last"] = lambda: os.pread(other, 4096, SIZE - 4096)[:1]
    locks["pread without the cache, behind"] = lambda: os.pread(other, 4096, (1 << 62))[:1]
print()
for i, (name, look) in enumerate(locks.items()):
    time.sleep(0.3)
    state, seen, _, _ = one(10 + i, try_(look), 0.001)
    # The longest one that began during the write, and how long after the write it ended.
    inside = [(b - a, a, b, said) for a, b, said in seen if state["start"] < a < state["end"]]
    if not inside:
        print(f"{name:32} nobody asked during the write")
        continue
    long, a, b, said = max(inside)[:4]
    ms = lambda t: (t - state["start"]) * 1e3
    print(f"{name:32} write {ms(state['end']):7.1f} ms, {len(inside):4} looks, longest {long * 1e3:8.3f} ms from {ms(a):6.1f} to {ms(b):6.1f}: {said!r}")
