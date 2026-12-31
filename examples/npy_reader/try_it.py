"""Write a file with NumPy, and read it with npy_reader, also while another thread writes to it.

pip install .
python try_it.py                 # a file that it makes itself
python try_it.py numbers.npy     # yours, also from a server: https://… or s3://… with fsspec
"""

import io
import os
import sys
import threading
import time

import npy_reader
import numpy as np


def write_over(path, content):
    with open(path, "r+b", buffering=0) as file:
        file.write(content)


def replace(path, content):
    with open(f"{path}.new", "wb") as file:
        file.write(content)
    os.replace(f"{path}.new", path)


def are_whole_versions(path):
    """Whether every answer is one version of the file, although another thread writes the next one every few ms."""
    versions = []
    for number in range(2):
        file = io.BytesIO()
        np.save(file, np.full((1000, 1200), number, "i4"))
        versions.append(file.getvalue())
    with open(path, "wb") as file:
        file.write(versions[0])
    # macOS does not tell that somebody writes over old bytes at this moment. A new file is safe everywhere.
    change = replace if sys.platform == "darwin" else write_over
    is_done = threading.Event()

    def write():
        while not is_done.is_set():
            for version in versions:
                change(path, version)
                time.sleep(0.003)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        return all(len(np.unique(npy_reader.read(path))) == 1 for _ in range(50))
    finally:
        is_done.set()
        writer.join()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        numbers = npy_reader.read(sys.argv[1])
        print(numbers.dtype, numbers.shape)
    else:
        made = np.random.default_rng(6).normal(size=(1000, 2000))
        np.save("numbers.npy", made)
        print("the same numbers:", np.array_equal(npy_reader.read("numbers.npy"), made))
        with open("numbers.npy", "rb") as file:
            print("the same from a file that is open:", np.array_equal(npy_reader.read(file), made))
        print("whole versions of a file that changes:", are_whole_versions("changing.npy"))
