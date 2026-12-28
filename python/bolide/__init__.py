"""Pixels of FITS images, without reading or decoding the rest."""

TYPE_CHECKING = False
if TYPE_CHECKING:
    from bolide.contents import info
    from bolide.core import Image, cutouts, open

__version__ = "0.1.0"
__all__ = ["Image", "cutouts", "info", "open"]


def __getattr__(name):
    """What opens images comes with the first one who asks for it. Torchfits only needs the compiled module, and a command that
    ends after a few milliseconds should not wait for anything else."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "info":
        from bolide.contents import info

        globals()["info"] = info
        return info
    from bolide import core

    globals().update({"Image": core.Image, "cutouts": core.cutouts, "open": core.open})
    return globals()[name]


def __dir__():
    return sorted({*globals(), *__all__})
