"""Pixels of FITS images, without reading or decoding the rest.

    image = bolide.open("stk-r.fits")  # the first image in the file, or for example hdu="SCI"
    cutouts = image.cutouts([(3000, 2000), (10, 4500)], 64, 64)  # [2, 64, 64], each from its lowest pixel (y, x) on

`bolide.info` lists the HDUs of a file, and `bolide.cutouts` reads from many images. `help(bolide.open)` has all
arguments, and https://github.com/astroai/bolide/tree/main/docs the guides.
"""

TYPE_CHECKING = False
if TYPE_CHECKING:
    from bolide.contents import info
    from bolide.core import Image, cutouts, keep_unpacked, open

__version__ = "0.1.0"
__all__ = ["Image", "cutouts", "info", "keep_unpacked", "open"]


def __getattr__(name):
    """What opens images comes with the first one who asks for it. Torchfits only needs the compiled module, and a
    command that ends after a few milliseconds should not wait for anything else."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "info":
        from bolide.contents import info

        globals()["info"] = info
        return info
    from bolide import core

    globals().update({name: getattr(core, name) for name in __all__ if name != "info"})
    return globals()[name]


def __dir__():
    return sorted({*globals(), *__all__})
