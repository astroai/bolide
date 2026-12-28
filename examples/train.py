"""Train a small network on cutouts from many images, with labels and masks. It needs PyTorch.

    python train.py                                             # on images that it makes itself, in some seconds
    python train.py list.csv                                    # on yours, without masks
    python train.py list.csv --label CLASS                      # if the column with the labels has another name
    python train.py list.csv --hdu SCI --mask-hdu MASK          # with masks
    python train.py list.csv --workers 8 --start spawn          # with processes that read, started in this way

list.csv has a line `image,y,x,label` for each object: a file, the pixel of the object there, counted from 0, and what
the network should learn to tell, as a number or a word. `cutouts_for_a_catalogue.py` makes such a list from positions on
the sky. A mask is another HDU of the same file, in which every pixel that is not 0 is a bad one. If masks have files of
their own, add a column `mask`.
"""

import argparse
import csv
import functools
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, default_convert, random_split

import bolide

SIZE = 32


@functools.lru_cache(maxsize=256)
def opened(path, hdu):
    """An image that stays open for the next batches. A process may only have so many files open, often 1,024, and so each
    worker keeps the last 256."""
    return bolide.open(path, hdu=hdu)


class Stamps(Dataset):
    """Cutouts around objects as [2, SIZE, SIZE], the pixels and which of them are good, and the label of each."""

    def __init__(self, path, hdu, mask_hdu, label="label"):
        with open(path, newline="") as file:
            rows = list(csv.DictReader(file))
        # Tensors and one short list. Many objects of Python would be copied into every worker, one after the other.
        files = [(row["image"], row.get("mask") or row["image"]) for row in rows]
        self.files = sorted(set(files))
        number = {both: number for number, both in enumerate(self.files)}
        self.image = torch.tensor([number[both] for both in files])
        self.corners = torch.tensor([(int(row["y"]) - SIZE // 2, int(row["x"]) - SIZE // 2) for row in rows])
        self.classes = sorted({row[label] for row in rows})
        self.labels = torch.tensor([self.classes.index(row[label]) for row in rows])
        self.hdu, self.mask_hdu = hdu, mask_hdu
        self.has_masks = mask_hdu is not None or "mask" in rows[0]

    def __len__(self):
        return len(self.labels)

    def __getitems__(self, numbers):
        """A whole batch at once, for which the DataLoader asks if a Dataset has this method."""
        numbers = torch.tensor(numbers)
        corners = self.corners[numbers]
        images, which = self.image[numbers].unique(return_inverse=True)  # only those of this batch have to be open
        files = [self.files[image] for image in images.tolist()]
        images = [opened(path, self.hdu) for path, _ in files]
        pixels = bolide.cutouts(images, which, corners, SIZE, SIZE, fill=math.nan)
        is_good = pixels.isfinite()  # and so False outside of the image
        if self.has_masks:
            masks = [opened(mask_path, self.mask_hdu) for _, mask_path in files]
            is_good &= bolide.cutouts(masks, which, corners, SIZE, SIZE, fill=1) == 0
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
    data = Stamps(options.list, options.hdu, options.mask_hdu, options.label)
    for_test = len(data) // 5
    training, test = random_split(data, [len(data) - for_test, for_test])
    training = loader_of(training, options, device, shuffle=True, drop_last=True)
    test = loader_of(test, options, device)
    model = network(len(data.classes)).to(device)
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
    parser.add_argument("--mask-hdu", help="the name of the HDU with the mask. By default, there is none")
    parser.add_argument("--label", default="label", help="the column of the list with the labels")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--start", choices=("fork", "spawn", "forkserver"), default="fork")
    parser.add_argument("--epochs", type=int, default=3)
    options = parser.parse_args()
    if options.list is None:
        import made_up_sky

        options.list, options.hdu, options.mask_hdu = made_up_sky.survey().positions, "SCI", "MASK"
    main(options)
