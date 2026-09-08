"""Regression coverage for choice annotations in generated API documentation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from quartodoc import MdRenderer

griffe = pytest.importorskip("griffe")
pytest.importorskip("quartodoc")


@pytest.fixture(scope="module")
def renderer() -> MdRenderer:
    path = Path(__file__).parents[1] / "docs" / "quarto" / "_renderer.py"
    spec = importlib.util.spec_from_file_location("_renderer", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Renderer(table_style="description-list")


@pytest.mark.parametrize(
    ("annotation", "default"),
    [
        ('{None, "simple", "full"}, optional', "'simple'"),
        ('{"median", "mean"} or None, optional', "None"),
        ('{"mean", "median"}', None),
    ],
)
def test_choice_annotations_preserve_options_and_signature_defaults(
    renderer: MdRenderer, annotation: str, default: str | None
) -> None:
    parent = griffe.Function(
        "example",
        parameters=griffe.Parameters(griffe.Parameter("choice", default=default)),
    )
    doc = griffe.Docstring(
        f"Summary.\n\nParameters\n----------\nchoice : {annotation}\n    Pick a value.",
        parent=parent,
        parser="numpy",
    )
    parsed_parameter = doc.parsed[1].value[0]
    original = (str(parsed_parameter.annotation), parsed_parameter.default)

    rendered = renderer.render(doc)
    choice_type = annotation.removesuffix(", optional").replace('"', "\\'")
    assert f"[{choice_type}]{{.parameter-annotation}}" in rendered
    if default is None:
        assert ".parameter-default" not in rendered
    else:
        escaped_default = default.replace("'", "\\'")
        assert f"[{escaped_default}]{{.parameter-default}}" in rendered

    # Rendering must be reproducible without altering shared parser objects.
    assert renderer.render(doc) == rendered
    assert (str(parsed_parameter.annotation), parsed_parameter.default) == original
