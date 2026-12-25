"""bolide itself, with an index that was saved before. So `open` does not have to decode the image."""

import bolide


class Image:
    def __init__(self, path, hdu, index):
        self._image = bolide.open(path, hdu, index=index)
        self.shape = self._image.shape

    def cutouts(self, corners, height, width, out):
        self._image.cutouts(corners, height, width, out=out)


def prepare(path, hdu, sidecar):
    bolide.open(path, hdu).save_index(sidecar)


def open(path, hdu, sidecar=None):
    return Image(path, hdu, sidecar)
