"""Batches that a worker process hands over in memory that comes back to it."""

import collections
import gc
import multiprocessing
import os
import pickle
import random
import signal
import sys
import time

import pytest

from bolide import _native

torch = pytest.importorskip("torch")
pytest.importorskip("torch.multiprocessing")  # teaches pickle how to send tensors

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="only Linux has such memory")
Pair = collections.namedtuple("Pair", "x y")


@pytest.fixture(autouse=True)
def one_thread():
    """The threads of PyTorch are not there in a child process, and it would wait for them."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def tensor(number, shape, dtype="float32"):
    """Numbers that nobody mistakes for those of another batch, in shared memory if there is any."""
    room = _native.shared_room(shape, dtype)
    out = torch.empty(shape, dtype=getattr(torch, dtype)) if room is None else room
    return out.fill_(number % 100 if dtype != "bool" else number % 2)


def batch(number):
    image = tensor(number, (3, 100, 120))
    return {
        "image": image,
        "same": image,
        "part": image[1],
        "gaps": image[:, 3:, 5:],
        "small": torch.arange(number, number + 7),
        "pair": Pair(tensor(number, (5, 6), "float64"), [tensor(number, (70_000,), "bool"), "text", None]),
        "types": (torch.full((3,), number, dtype=torch.bfloat16), torch.full((2, 2), 1j * number)),
        "number": number,
        "scalar": torch.tensor(number / 2),
        "empty": torch.empty(0, 5),
        "wants gradients": torch.full((4,), float(number), requires_grad=True),
        "elsewhere": torch.empty(3, device="meta"),
        "sparse": torch.full((2, 2), float(number)).to_sparse(),
    }


def check(found, number):
    """Whatever comes out has the numbers of this batch."""
    same(found, batch(number))


def same(one, other):
    assert type(one) is type(other)
    if isinstance(other, torch.Tensor):
        assert (one.dtype, one.shape, one.device, one.layout) == (other.dtype, other.shape, other.device, other.layout)
        assert one.requires_grad == other.requires_grad
        if one.device.type == "cpu":
            assert torch.equal(one.to_dense(), other.to_dense())
    elif isinstance(other, dict):
        assert list(one) == list(other)
        for key, value in other.items():
            same(one[key], value)
    elif isinstance(other, (list, tuple)):
        assert len(one) == len(other)
        for a, b in zip(one, other, strict=True):
            same(a, b)
    else:
        assert one == other


def work(make, orders, results):
    """Batches in the order in which somebody asks for them."""
    torch.set_num_threads(1)
    while (number := orders.get()) is not None:
        results.put((number, _native.leaving(make(number))))
    # The other side has everything before this process ends, as in a DataLoader.
    results.put(None)
    orders.get()


class Worker:
    def __init__(self, make=batch, context="fork"):
        self.context = multiprocessing.get_context(context)
        self.orders, self.results = self.context.SimpleQueue(), self.context.Queue()
        self.process = self.context.Process(target=work, args=(make, self.orders, self.results), daemon=True)
        self.process.start()

    def __enter__(self):
        return self

    def ask(self, number):
        self.orders.put(number)

    def get(self):
        return self.results.get(timeout=60)

    def __exit__(self, *_):
        if self.process.is_alive():
            self.orders.put(None)
            while self.results.get(timeout=60) is not None:
                pass
            self.orders.put(None)
        self.process.join()


def files_of(process):
    """The blocks that a process has open."""
    places = [f"/proc/{process.pid}/fd/{name}" for name in os.listdir(f"/proc/{process.pid}/fd")]
    return sum("memfd:bolide" in os.readlink(place) for place in places)


def maps():
    """The blocks that this process has in its memory."""
    with open("/proc/self/maps") as file:
        return sum("memfd:bolide" in line for line in file)


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_batches_arrive_as_they_left(context):
    with Worker(context=context) as worker:
        for number in range(12):
            worker.ask(number)
            found, result = worker.get()
            assert found == number
            check(result, number)
        # The first one is on its way as PyTorch sends it. From then on, only a few blocks go back and forth.
        assert 1 < files_of(worker.process) <= 10
        assert maps() > 0
        del result
        assert maps() == 0


def test_numbers_stay_while_somebody_has_them():
    """Many batches at once, dropped in any order, and some are changed here."""
    draw = random.Random(3)
    with Worker() as worker:
        kept, changed = {}, {}
        for number in range(400):
            worker.ask(number)
            if number % 3 == 2:
                worker.ask(-number)
            for _ in range(1 + (number % 3 == 2)):
                found, result = worker.get()
                kept[found] = result
            if draw.random() < 0.3:
                found = draw.choice(list(kept))
                changed[found] = kept.pop(found)["image"].mul_(3)
            while len(kept) > 12 or (kept and draw.random() < 0.4):
                found = draw.choice(list(kept))
                check(kept.pop(found), found)
            while len(changed) > 5:
                found = draw.choice(list(changed))
                assert (changed.pop(found) == 3 * (found % 100)).all()
        assert files_of(worker.process) <= 70


def test_one_part_keeps_the_block():
    with Worker(small_and_large) as worker:
        parts = {}
        for number in range(50):
            worker.ask(number)
            _, (large, small, tiny) = worker.get()
            parts[number] = [large[5:7], small.numpy()[3:], tiny]
            del large, small, tiny
        for number, some in parts.items():
            assert all((part == number).all() for part in some)


def small_and_large(number):
    number %= 100
    return tensor(number, (900, 200)), torch.full((50,), number), torch.full((3,), number)


def test_a_child_process_keeps_what_it_got():
    with Worker(small_and_large) as worker:
        for number in range(3):
            worker.ask(number)
            _, result = worker.get()
        reader, writer = os.pipe()
        child = os.fork()
        if child == 0:
            # The parent has dropped its batch, and has got others meanwhile.
            os.close(writer)
            os.read(reader, 1)
            is_right = all((part == 2).all() for part in result)
            del result
            os._exit(0 if is_right else 1)
        os.close(reader)
        del result
        for number in range(10, 60):
            worker.ask(number)
            assert all((part == number).all() for part in worker.get()[1])
        os.write(writer, b"x")
        os.close(writer)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0


def test_batches_outlive_their_worker():
    worker = Worker(small_and_large)
    results = []
    for number in range(6):
        worker.ask(number)
        results.append(worker.get())
    os.kill(worker.process.pid, signal.SIGKILL)
    worker.process.join()
    for number, result in results:
        assert all((part == number).all() for part in result)
        result[0].add_(1)
    assert maps() > 0
    del results, result
    gc.collect()
    assert maps() == 0


def test_somebody_who_keeps_all_batches_needs_no_more_files():
    with Worker(small_and_large) as worker:
        results = []
        for number in range(300):
            worker.ask(number)
            results.append(worker.get())
        assert files_of(worker.process) <= 70
        assert len(os.listdir("/proc/self/fd")) < 100
        for number, result in results:
            assert all((part == number % 100).all() for part in result)


def test_the_memory_of_a_worker_goes_when_nobody_needs_it():
    with Worker(small_and_large) as worker:
        for number in range(10):
            worker.ask(number)
            worker.get()
        assert files_of(worker.process) >= 2
        end = time.monotonic() + 30
        # Only the question whether anybody can open a block stays.
        while files_of(worker.process) > 1 and time.monotonic() < end:
            time.sleep(0.5)
        assert files_of(worker.process) == 1
        worker.ask(77)
        assert all((part == 77).all() for part in worker.get()[1])


def nothing_kept(number):
    _native.keep_memory(0)
    return small_and_large(number)


def test_nobody_gets_such_memory_who_wants_none():
    with Worker(nothing_kept) as worker:
        for number in range(5):
            worker.ask(number)
            assert all((part == number).all() for part in worker.get()[1])
        assert maps() == 0
        assert files_of(worker.process) == 1


def test_there_is_no_room_for_a_process_that_sends_nothing():
    assert _native.shared_room((100, 1000), "float32") is None
    code = "from bolide import _native; assert _native.shared_room((100, 1000), 'float32') is None"
    assert os.spawnl(os.P_WAIT, sys.executable, sys.executable, "-c", code) == 0


def dumps(value):
    from multiprocessing.reduction import ForkingPickler

    return bytes(ForkingPickler.dumps(value))


def answered():
    """This process has sent something to itself."""
    pickle.loads(dumps(_native.leaving(1)))


def test_a_message_that_is_damaged_is_an_error():
    pid = os.fork()
    if pid:
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
        return
    try:
        answered()
        value = _native.leaving({"a": tensor(5, (100, 1000)), "b": [torch.arange(9)]})
        arrive, (message, rest, make) = value.__reduce__()
        assert rest == {"a": None, "b": [None]} and make is None
        found = arrive(message, rest, None)
        same(found, {"a": torch.full((100, 1000), 5.0), "b": [torch.arange(9)]})
        draw = random.Random(4)
        for _ in range(3000):
            wrong = bytearray(message)
            for _ in range(draw.randint(1, 3)):
                wrong[draw.randrange(len(wrong))] ^= 1 << draw.randrange(8)
            # Shapes and places can still be possible, but nothing outside of the blocks.
            for part in (bytes(wrong), message[: draw.randrange(len(message))]):
                try:
                    result = arrive(part, rest, None)
                except (OSError, RuntimeError, ValueError, MemoryError):
                    continue
                str(result)
        os._exit(0)
    except BaseException:
        import traceback

        traceback.print_exc()
        os._exit(1)


def test_make_gets_the_parts():
    answer = pickle.loads(dumps(_native.leaving((1, [2]), Pair)))
    assert answer == Pair(1, [2]) and type(answer) is Pair
    deep = []
    deep.append(deep)
    assert type(pickle.loads(dumps(_native.leaving(deep)))) is list
