import shutil

import pytest

from mathocr.metrics import compiles
from mathocr.normalize import normalize
from mathocr.postprocess import repair

BAD = r"[ \begin { m a t r i x } 0 & 1 \\ 0 & 0 \end { m a t r i x } ]"


def test_repair_glues_environment_names():
    assert repair(BAD) == r"[ \begin{matrix} 0 & 1 \\ 0 & 0 \end{matrix} ]"
    assert repair(r"\begin { a r r a y } { c c } a \end { a r r a y }") == r"\begin{array} { c c } a \end{array}"


def test_repair_leaves_other_text_and_scoring_unchanged():
    s = r"\frac { 1 } { 2 } + \operatorname { c o s } x"
    assert repair(s) == s
    assert normalize(repair(BAD)) == normalize(BAD)


BROKEN_HAT_CAL = r"\hat { \mathcal } { H } = d \hat { \mathcal } { B }"
BROKEN_HAT_BF = r"\hat { \mathbf } { E }"
BROKEN_SUM = r"\mathop \sum \limits ^ { \mathcal } { F }"


def test_repair_broken_font_groups_from_old_normalizer():
    assert repair(r"\hat { \mathcal } { H }") == r"\hat { \mathcal { H } }"
    assert repair(BROKEN_HAT_BF) == r"\hat { \mathbf { E } }"
    assert repair(BROKEN_SUM) == r"\mathop \sum \limits ^ { \mathcal { F } }"
    assert repair(BROKEN_HAT_CAL) == r"\hat { \mathcal { H } } = d \hat { \mathcal { B } }"
    assert repair(r"{ \mathcal } { H }") == r"{ \mathcal { H } }"
    assert repair(r"{\mathcal}{H}") == r"{ \mathcal { H } }"
    assert repair(r"{ \mathbb } { R }") == r"{ \mathbb { R } }"
    assert repair(r"{ \mathfrak } { g }") == r"{ \mathfrak { g } }"
    assert repair(r"{ \mathrm } { d }") == r"{ \mathrm { d } }"
    assert repair(r"{ \mathit } { x }") == r"{ \mathit { x } }"


def test_repair_broken_font_groups_nested_braces():
    assert repair(r"{ \mathcal } { \hat { H } }") == r"{ \mathcal { \hat { H } } }"
    assert repair(r"\hat { \mathcal } { \tilde { \mathbf } { E } }") == (
        r"\hat { \mathcal { \tilde { \mathbf { E } } } }"
    )
    assert repair(r"{ \mathcal } { { H } }") == r"{ \mathcal { { H } } }"


def test_repair_leaves_valid_font_commands_unchanged():
    for s in (
        r"\mathcal { H }",
        r"\hat { \mathcal { H } }",
        r"{ \mathcal { H } }",
        r"\mathbf { E }",
        r"\hat { \mathbf { E } }",
        r"x ^ { \mathcal { F } }",
        r"\frac { \mathcal { H } } { 2 }",
        r"{ a } { b }",
        r"\frac { a } { b }",
        r"\hat { H }",
    ):
        assert repair(s) == s, s


def test_repair_is_idempotent():
    samples = [
        BAD,
        BROKEN_HAT_CAL,
        BROKEN_HAT_BF,
        BROKEN_SUM,
        r"{\mathbf}{E}",
        r"{ \mathcal } { \hat { H } }",
        r"\hat { \mathcal { H } }",
        r"\frac { 1 } { 2 }",
        r"\begin { m a t r i x } { \mathcal } { H } \end { m a t r i x }",
    ]
    for s in samples:
        once = repair(s)
        assert repair(once) == once, s


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="needs TeX Live")
def test_repaired_output_compiles():
    assert not compiles(BAD)
    assert compiles(repair(BAD))


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="needs TeX Live")
def test_repaired_broken_font_groups_compile():
    broken = [
        r"\hat { \mathcal } { H }",
        r"\hat { \mathbf } { E }",
        r"\mathop \sum ^ { \mathcal } { F }",
        r"\hat { \mathcal } { H } = d \hat { \mathcal } { B }",
    ]
    for s in broken:
        assert not compiles(s), s
        assert compiles(repair(s)), repair(s)
