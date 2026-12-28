"""Makes docs/reference.md from the docstrings of the package. Run it after a change to one of them:

    python docs/make_reference.py

`tests/test_documents.py` says when that was forgotten.
"""

import inspect
import re
import textwrap
from pathlib import Path

import bolide
from bolide import contents, core, tensors

PAGE = Path(__file__).with_name("reference.md")
WIDTH = 120

HEAD = """\
# Reference

All functions and classes of the Python package, with all of their arguments. [The guides](README.md) show how to use
them. `help(bolide.open)` says the same in Python. [`make_reference.py`](make_reference.py) makes this page
from the docstrings, so change it there.
"""

SHELL = """\
## `bolide info FILE`

A command for the shell. It prints a line for each HDU of a file, as `print(hdu)` does for what `bolide.info` returns.
`bolide --help` lists the other commands, which are for work on bolide itself.
"""

# What the page has, in this order. The methods of a class come behind it.
PUBLIC = {
    "bolide.open": bolide.open,
    "bolide.Image": bolide.Image,
    "bolide.cutouts": bolide.cutouts,
    "bolide.info": bolide.info,
    "bolide.keep_unpacked": bolide.keep_unpacked,
    "bolide.contents.Hdu": contents.Hdu,
    "bolide.core.built_in_kernels": core.built_in_kernels,
    "bolide.tensors.Numbers": tensors.Numbers,
}


def methods(kind):
    """Those that somebody has written down for this class. A tuple has others, and properties are among the attributes."""
    return [name for name, value in vars(kind).items() if inspect.isfunction(value) and not name.startswith("_")]


def signature(name, function):
    """How to call it, with types and defaults, as one writes it in Python."""
    shape = inspect.signature(function)
    arguments = [argument for argument in shape.parameters.values() if argument.name != "self"]
    end = "" if shape.return_annotation in (shape.empty, "None") else f" -> {shape.return_annotation}"
    line = f"{name}({', '.join(map(text_of, arguments))}){end}"
    if len(line) <= WIDTH - 20:
        return line
    return "\n".join([f"{name}(", *(f"    {text_of(argument)}," for argument in arguments), f"){end}"])


def text_of(argument):
    """An argument with its type and its default. The annotations are text already, and stay as they were written."""
    default = "" if argument.default is argument.empty else argument.default
    if isinstance(default, str) and default:
        default = f'"{default}"'
    if argument.annotation is argument.empty:
        return f"{argument.name}={default}" if default != "" else argument.name
    return f"{argument.name}: {argument.annotation}" + (f" = {default}" if default != "" else "")


def body(docstring):
    """A docstring as Markdown. Its lines `name: text`, with more text below them, become a list."""
    parts = []
    for part in inspect.cleandoc(docstring).split("\n\n"):
        if re.match(r"\w+(, \w+)*: ", part):
            items = re.split(r"\n(?=\S)", part)
            parts.append("\n".join(filled("- " + bold(item), "  ") for item in items))
        else:
            parts.append(filled(part))
    return "\n\n".join(parts)


def bold(item):
    names, text = item.split(": ", 1)
    return ", ".join(f"**`{name}`**" for name in names.split(", ")) + f": {text}"


def filled(text, indent=""):
    # What is between backticks stays in one line, or it would not be easy to search for.
    text = re.sub(r"`[^`]*`", lambda code: code[0].replace(" ", "\0"), " ".join(text.split()))
    lines = textwrap.wrap(text, WIDTH, subsequent_indent=indent, break_long_words=False, break_on_hyphens=False)
    return "\n".join(lines).replace("\0", " ")


def section(level, name, thing):
    call = "" if name.endswith((".Image", ".Hdu")) else f"```python\n{signature(name, thing)}\n```\n\n"
    return f"{'#' * level} `{name}`\n\n{call}{body(thing.__doc__)}\n"


def page():
    parts = [HEAD]
    for name, thing in PUBLIC.items():
        parts.append(section(2, name, thing))
        if inspect.isclass(thing):
            instance = thing.__name__.lower()
            parts += [section(3, f"{instance}.{of}", getattr(thing, of)) for of in methods(thing)]
    return "\n".join([*parts, SHELL])


if __name__ == "__main__":
    PAGE.write_text(page(), encoding="utf8")
