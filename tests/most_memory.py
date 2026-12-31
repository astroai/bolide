"""How much memory this process has had at most."""

import ctypes
import sys


class Counters(ctypes.Structure):
    """`PROCESS_MEMORY_COUNTERS` of Windows."""

    _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32), ("most", ctypes.c_size_t)]
    _fields_ += [(f"other_{i}", ctypes.c_size_t) for i in range(7)]


def most():
    """In bytes, since the process began, or since `begin_again`."""
    if sys.platform == "win32":
        counters = Counters(ctypes.sizeof(Counters))
        this = ctypes.c_void_p(-1)
        assert ctypes.windll.kernel32.K32GetProcessMemoryInfo(this, ctypes.byref(counters), counters.size)
        return counters.most
    if sys.platform != "linux":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # What `getrusage` says there also counts the program that has started this one.
    with open("/proc/self/status") as about:
        return next(int(line.split()[1]) << 10 for line in about if line.startswith("VmHWM"))


def begin_again():
    """Count from now on, where the system can do this. Otherwise what came before can hide what comes later."""
    if sys.platform == "linux":
        with open("/proc/self/clear_refs", "w") as order:
            order.write("5")
