"""What several files of tests need: the modules in Rust that they try, built and imported."""

import importlib
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from servers import BYTES, Server

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()


@pytest.fixture(scope="session")
def build(tmp_path_factory):
    """Builds a module of Python in Rust: a package, or an example of one. It returns the folder with the module."""
    if shutil.which("cargo") is None:
        pytest.skip("there is no cargo")
    env = dict(os.environ)
    if platform.system() == "Darwin":  # Python itself has the functions that a module needs, but only once it runs
        env["RUSTFLAGS"] = "-C link-arg=-undefined -C link-arg=dynamic_lookup"
    library = {"Darwin": "lib{}.dylib", "Windows": "{}.dll"}.get(platform.system(), "lib{}.so")
    ending = ".pyd" if platform.system() == "Windows" else ".abi3.so"

    def build(package, example=None):
        # Without `--release`, Rust sees whether each unsafe slice is one that there can be.
        options = ["--features", "python", "--example", example] if example else []
        command = ["cargo", "build", "--quiet", "--package", package, *options]
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        folder = tmp_path_factory.mktemp(example or package)
        made = TARGET / "debug" / ("examples" if example else ".") / library.format(example or package)
        shutil.copy(made, folder / f"{example or package}{ending}")
        return folder

    return build


@pytest.fixture(scope="session")
def load(build):
    """Builds such a module, and imports it. Processes that come from this one find it as well."""
    folders = []

    def load(package, example=None):
        folder = str(build(package, example))
        folders.append(folder)
        sys.path.insert(0, folder)
        return importlib.import_module(example or package)

    yield load
    for folder in folders:
        sys.path.remove(folder)


@pytest.fixture
def key():
    """Presses Ctrl-C after so many seconds. A shell that starts something in the background makes it deaf for that."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    # `os.kill` ends a process of Windows, whatever the signal is.
    press = signal.raise_signal if platform.system() == "Windows" else lambda key: os.kill(os.getpid(), key)
    yield lambda seconds: threading.Timer(seconds, press, (signal.SIGINT,)).start()
    signal.signal(signal.SIGINT, before)


@pytest.fixture(scope="session")
def far(load):
    return load("bolide-far", "from_afar")


@pytest.fixture
def server(tmp_path):
    pytest.importorskip("aiohttp")
    (tmp_path / "numbers").write_bytes(BYTES)
    server = Server(tmp_path)
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="session")
def base(load):
    return load("bolide-base", "handoff")


@pytest.fixture(params=["torch", "jax", "numpy"])
def library(request):
    pytest.importorskip(request.param)
    return request.param


@pytest.fixture
def module(library):
    return importlib.import_module("jax.numpy" if library == "jax" else library)


@pytest.fixture
def wide(library):
    """JAX with 64 bits."""
    if library != "jax":
        yield
        return
    import jax

    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)
