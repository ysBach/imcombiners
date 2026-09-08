"""Preserve NumPy docstring option sets and signature defaults in API pages."""

from __future__ import annotations

import re
from copy import copy

from griffe import Docstring, DocstringSectionKind, parse_docstring_annotation
from plum import dispatch
from quartodoc import MdRenderer

_CHOICE_PARAMETER = re.compile(
    r"^(\w+(?:,\s*\w+)*) : (\{[^\n}]+\}(?: or None)?)(?:, optional)?$",
    re.MULTILINE,
)


class Renderer(MdRenderer):
    """Keep choice notation that Griffe's NumPy parser otherwise discards."""

    style = "numpy-choices"

    @dispatch
    def render(self, doc: Docstring) -> str:
        choices = {
            name.strip(): annotation
            for names, annotation in _CHOICE_PARAMETER.findall(doc.value)
            for name in names.split(",")
        }
        if not choices:
            return super().render(doc)

        # Patch copies only: other consumers may reuse the parsed docstring.
        patched = copy(doc)
        patched.parsed = [copy(section) for section in doc.parsed]
        parameters = getattr(doc.parent, "parameters", {})
        for section in patched.parsed:
            if section.kind != DocstringSectionKind.parameters:
                continue
            section.value = [copy(param) for param in section.value]
            for param in section.value:
                if param.name in choices:
                    param.annotation = parse_docstring_annotation(
                        choices[param.name], doc
                    )
                    if param.name in parameters:
                        param.value = parameters[param.name].default

        return super().render(patched)
