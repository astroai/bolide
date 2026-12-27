"""Train a small network on cutouts from many images, with labels and masks. It needs PyTorch.

    python train.py                                             # on images that it makes itself, in some seconds
    python train.py list.csv --hdu SCI --mask-hdu MASK          # on yours
    python train.py list.csv --workers 8 --start spawn          # with processes that read, started in this way

list.csv has a line `image,y,x,label` for each object: a file, the pixel of the object there, counted from 0, and a
number from 0 on. The mask is another HDU of the same file, in which every pixel that is not 0 is a bad one. If it is in
a file of its own, add a column `mask` to the list.
"""

import argparse
import csv
import functools
import itertools
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, default_convert, random_split

import bolide

SIZE = 32


@functools.lru_cache(maxsize=256)
def opened(path, hdu):
    """An image that stays open for the next batches. Each of them takes a descriptor, of which a process may have 1,024
    on many systems, and so each worker keeps the last 256."""
    return bolide.open(path, hdu=hdu)


class Stamps(Dataset):
    """Cutouts around objects as [2, SIZE, SIZE], the pixels and which of them are good, and the label of each."""

    def __init__(self, path, hdu, mask_hdu):
        with open(path, newline="") as file:
            rows = list(csv.DictReader(file))
        # Tensors and one short list. Many objects of Python would be copied into every worker, one after the other.
        files = [(row["image"], row.get("mask") or row["image"]) for row in rows]
        self.files = sorted(set(files))
        number = {both: number for number, both in enumerate(self.files)}
        self.image = torch.tensor([number[both] for both in files])
        self.corners = torch.tensor([(int(row["y"]) - SIZE // 2, int(row["x"]) - SIZE // 2) for row in rows])
        self.labels = torch.tensor([int(row["label"]) for row in rows])
        self.hdu, self.mask_hdu = hdu, mask_hdu

    def __len__(self):
        return len(self.labels)

    def __getitems__(self, numbers):
        """A whole batch at once, for which the DataLoader asks if a Dataset has this method."""
        numbers = torch.tensor(numbers)
        numbers = numbers[self.image[numbers].argsort()]  # one call for all objects of an image
        pixels = torch.empty(len(numbers), SIZE, SIZE)
        is_good = torch.empty(len(numbers), SIZE, SIZE, dtype=torch.bool)
        first = 0
        for image, same in itertools.groupby(self.image[numbers].tolist()):
            end = first + len(list(same))
            path, mask_path = self.files[image]
            corners = self.corners[numbers[first:end]]
            opened(path, self.hdu).cutouts(corners, SIZE, SIZE, out=pixels[first:end], fill=math.nan)
            mask = opened(mask_path, self.mask_hdu)
            # In the type of the mask, so that no bit gets lost. Outside of the image, all pixels are bad.
            is_good[first:end] = mask.cutouts(corners, SIZE, SIZE, dtype=mask.dtype, fill=1) == 0
            first = end
        is_good &= pixels.isfinite()
        return torch.stack((normalized(pixels, is_good), is_good.float()), dim=1), self.labels[numbers]


def normalized(pixels, is_good):
    """Without the background, in units of the noise, with bright pixels made fainter, and 0 for bad ones."""
    flat = pixels.masked_fill(~is_good, math.nan).flatten(1)
    flat = flat - flat.nanmedian(dim=1, keepdim=True).values
    noise = 1.5 * flat.abs().nanmedian(dim=1, keepdim=True).values
    return (flat / noise.clamp(min=1e-30)).asinh().nan_to_num(0).view_as(pixels)


def network(labels):
    return nn.Sequential(
        *(nn.Conv2d(2, 16, 5, stride=2), nn.ReLU()),
        *(nn.Conv2d(16, 32, 3, stride=2), nn.ReLU()),
        *(nn.Flatten(), nn.LazyLinear(32), nn.ReLU(), nn.Linear(32, labels)),
    )


def loader_of(data, options, device, **more):
    return DataLoader(
        data,
        batch_size=64,
        num_workers=options.workers,
        multiprocessing_context=options.start if options.workers else None,
        persistent_workers=options.workers > 0,  # so that the images stay open for the next epoch
        pin_memory=device == "cuda",
        collate_fn=default_convert,  # because __getitems__ gives a whole batch already
        **more,
    )


def main(options):
    torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Stamps(options.list, options.hdu, options.mask_hdu)
    for_test = len(data) // 5
    training, test = random_split(data, [len(data) - for_test, for_test])
    training = loader_of(training, options, device, shuffle=True, drop_last=True)
    test = loader_of(test, options, device)
    model = network(int(data.labels.max()) + 1).to(device)
    model(torch.zeros(1, 2, SIZE, SIZE, device=device))  # tells its layers their sizes
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for epoch in range(options.epochs):
        for stamps, labels in training:
            stamps, labels = stamps.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            loss = nn.functional.cross_entropy(model(stamps), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            are_right = [model(stamps.to(device)).argmax(dim=1).cpu() == labels for stamps, labels in test]
        print(f"epoch {epoch + 1}: {torch.cat(are_right).float().mean():.0%} of {for_test} objects are right")


if __name__ == "__main__":  # Processes that `spawn` starts import this file, and must not start a training.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("list", nargs="?")
    parser.add_argument("--hdu", help="the name of the HDU with the pixels. By default, it is the first image")
    parser.add_argument("--mask-hdu", help="the same for the mask")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--start", choices=("fork", "spawn", "forkserver"), default="fork")
    parser.add_argument("--epochs", type=int, default=3)
    options = parser.parse_args()
    if options.list is None:
        import made_up_sky

        options.list, options.hdu, options.mask_hdu = made_up_sky.survey().positions, "SCI", "MASK"
    main(options)
