"""Repair model output so it compiles, without changing what it says.

The training targets are normalized, token-spaced LaTeX, and the normalizer
splits environment names into letters (``\\begin { m a t r i x }``). pdflatex
rejects that, although the model read the formula correctly. ``repair`` glues
the letters of an environment name back together.

Older normalized targets also rewrote braced font switches into
``{ \\mathcal } { H }`` / ``{ \\mathbf } { E }``. Models trained on those
targets still emit that form, which pdflatex rejects. ``repair`` folds the
following group back into the font command: ``{ \\mathcal { H } }``.
Environment-name repair does not change ``normalize`` scores; the font-group
repair restores a command argument so the expression can compile.
"""
import re

_ENV = re.compile(r"(\\(?:begin|end))\s*\{\s*((?:[A-Za-z*]\s*)+)\}")
_BROKEN_FONT = re.compile(
    r"\{\s*(\\(?:mathcal|mathbf|mathbb|mathfrak|mathrm|mathit))\s*\}\s*\{"
)


def _glue(m):
    return m.group(1) + "{" + re.sub(r"\s+", "", m.group(2)) + "}"


def _matching_brace(s, i):
    """Index of the ``}`` closing ``s[i] == '{'``, or None. Skips ``\\{`` / ``\\}``."""
    depth = 0
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _repair_broken_fonts(latex):
    """``{ \\mathcal } { H }`` -> ``{ \\mathcal { H } }``, including nested braces."""
    out, i, n = [], 0, len(latex)
    while i < n:
        m = _BROKEN_FONT.match(latex, i)
        if not m:
            out.append(latex[i])
            i += 1
            continue
        arg_open = m.end() - 1
        arg_close = _matching_brace(latex, arg_open)
        if arg_close is None:
            out.append(latex[i])
            i += 1
            continue
        inner = _repair_broken_fonts(latex[arg_open + 1:arg_close]).strip()
        out.append("{ " + m.group(1) + " { " + inner + " } }")
        i = arg_close + 1
    return "".join(out)


def repair(latex):
    return _ENV.sub(_glue, _repair_broken_fonts(latex))
