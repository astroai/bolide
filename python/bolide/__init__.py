"""Pixels of FITS images, without reading or decoding the rest."""

TYPE_CHECKING = False
if TYPE_CHECKING:
    from bolide.core import Image, open

__all__ = ["Image", "open"]


def __getattr__(name):
    """What opens images comes with the first one who asks for it. Torchfits only needs the compiled module, and a command that
    ends after a few milliseconds should not wait for anything else."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from bolide import core

    globals().update((known, getattr(core, known)) for known in __all__)
    return globals()[name]


def __dir__():
    return sorted({*globals(), *__all__})
