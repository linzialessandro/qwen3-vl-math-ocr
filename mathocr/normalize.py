"""LaTeX normalization so that three datasets with different conventions can be
scored on the same scale.

im2latex writes ``\\frac { d } { d t }``, MathWriting writes ``\\frac{d}{dt}``,
CROHME wraps formulas in ``\\[ ... \\]``. A model that outputs any of these for
the same picture should get the same score. ``normalize`` returns a token list;
``to_string`` joins it with single spaces.

What is canonicalized (all invisible or ambiguous in handwriting):
- math delimiters ``$``, ``\\[ \\]``, ``\\( \\)``, ``equation``/``align`` wrappers
- spacing commands (``\\,`` ``\\;`` ``\\quad`` ``~`` ``\\hspace{..}`` ...)
- ``\\left`` / ``\\right`` / ``\\big`` sizing, ``\\displaystyle``
- font wrappers that handwriting cannot show (``\\mathrm``, ``\\text``, ...)
- synonyms (``\\le``/``\\leq``, ``\\dfrac``/``\\frac``, ``\\to``/``\\rightarrow`` ...),
  and pairs a pen cannot tell apart (``\\bar``/``\\overline``, ``\\cdots``/``\\ldots``)
- ``x^2`` versus ``x^{2}``: scripts always get braces
- braces that group nothing (``{ \\frac{a}{b} }`` at top level)
What is kept: every visible symbol, ``\\mathbb`` / ``\\mathcal`` / ``\\mathbf``,
and final punctuation.
"""
import re

_TOKEN = re.compile(r"\\[a-zA-Z]+\*?|\\.|[^\s]")

DROP = {
    "\\,", "\\;", "\\:", "\\!", "\\ ", "~", "\\quad", "\\qquad", "\\enspace",
    "\\thinspace", "\\medspace", "\\thickspace", "\\negthinspace",
    "\\left", "\\right", "\\middle", "\\big", "\\Big", "\\bigg", "\\Bigg",
    "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\biggl", "\\biggr", "\\Biggl", "\\Biggr",
    "\\displaystyle", "\\textstyle", "\\scriptstyle", "\\scriptscriptstyle",
    "\\limits", "\\nolimits", "\\nonumber", "\\notag",
}
# commands whose argument is dropped entirely
DROP_WITH_ARG = {"\\hspace", "\\hspace*", "\\vspace", "\\vspace*", "\\label", "\\tag"}
# font wrappers that a pen cannot show: keep the argument, drop the command
UNWRAP = {"\\mathrm", "\\mathit", "\\textrm", "\\textit", "\\text", "\\mbox",
          "\\operatorname", "\\mathnormal", "\\textnormal", "\\rm", "\\it",
          "\\sf", "\\tt"}
SYNONYMS = {
    "\\le": "\\leq", "\\ge": "\\geq", "\\ne": "\\neq", "\\leqslant": "\\leq",
    "\\geqslant": "\\geq", "\\to": "\\rightarrow", "\\gets": "\\leftarrow",
    "\\dfrac": "\\frac", "\\tfrac": "\\frac", "\\cfrac": "\\frac",
    "\\lbrace": "\\{", "\\rbrace": "\\}", "\\lbrack": "[", "\\rbrack": "]",
    "\\vert": "|", "\\lvert": "|", "\\rvert": "|", "\\Vert": "\\|",
    "\\lVert": "\\|", "\\rVert": "\\|", "\\land": "\\wedge", "\\lor": "\\vee",
    "\\lnot": "\\neg", "\\iff": "\\Leftrightarrow", "\\implies": "\\Rightarrow",
    "\\dots": "\\ldots", "\\cdotp": "\\cdot", "\\bigcdot": "\\cdot",
    "\\varepsilon": "\\epsilon", "\\emptyset": "\\varnothing", "\\ast": "*",
    "\\bar": "\\overline", "\\widehat": "\\hat", "\\widetilde": "\\tilde",
    "\\hdots": "\\ldots", "\\cdots": "\\ldots", "\\dotsc": "\\ldots",
    "\\dotsb": "\\ldots", "\\mathellipsis": "\\ldots", "\\lt": "<", "\\gt": ">", "\\neq": "\\neq",
}
_WRAPPERS = re.compile(
    r"^\s*(\$\$|\$|\\\[|\\\(|\\begin\{(equation|align|displaymath|math)\*?\})"
    r"(.*?)"
    r"(\$\$|\$|\\\]|\\\)|\\end\{(equation|align|displaymath|math)\*?\})\s*$",
    re.S,
)


def strip_wrappers(s):
    s = s.strip()
    while True:
        m = _WRAPPERS.match(s)
        if not m:
            return s
        s = m.group(3).strip()


def tokenize(s):
    return _TOKEN.findall(s)


def _matching(toks, i):
    """Index of the brace closing toks[i] == '{', or None."""
    depth = 0
    for j in range(i, len(toks)):
        if toks[j] == "{":
            depth += 1
        elif toks[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return None


# old-style font switches: "{ \\bf C }" means "\\mathbf { C }"
SWITCHES = {"\\bf": "\\mathbf", "\\cal": "\\mathcal", "\\Bbb": "\\mathbb",
            "\\frak": "\\mathfrak", "\\boldsymbol": "\\mathbf", "\\bm": "\\mathbf",
            "\\pmb": "\\mathbf"}
# declaration-style switches that handwriting cannot show
UNWRAP_SWITCHES = {"\\rm", "\\it", "\\sf", "\\tt"}


def _copy_group(toks, i):
    """If toks[i] opens a balanced group, return (group tokens, index after it)."""
    if i < len(toks) and toks[i] == "{":
        k = _matching(toks, i)
        if k is not None:
            return toks[i:k + 1], k + 1
    return None, i


def _next_atom(toks, i):
    """One math atom at i: a token, plus a following braced group for a command."""
    group, j = _copy_group(toks, i)
    if group is not None:
        return group, j
    if i >= len(toks) or toks[i] == "}":
        return [], i
    atom = [toks[i]]
    j = i + 1
    if toks[i].startswith("\\"):
        group, j2 = _copy_group(toks, j)
        if group is not None:
            atom += group
            j = j2
    return atom, j


def _wrap_arg(tokens):
    if not tokens:
        return []
    if tokens[0] == "{" and _matching(tokens, 0) == len(tokens) - 1:
        return tokens
    return ["{"] + tokens + ["}"]


def _matching_open(toks, close_idx):
    """Index of the ``{`` matching toks[close_idx] == ``}``, or None."""
    depth = 0
    for j in range(close_idx, -1, -1):
        if toks[j] == "}":
            depth += 1
        elif toks[j] == "{":
            depth -= 1
            if depth == 0:
                return j
    return None


def _font_switch_group(toks, i, k):
    """True if toks[i:k+1] is ``{ SWITCH ... }`` (unwrap switches may lead)."""
    j = i + 1
    while j < k and toks[j] in UNWRAP_SWITCHES:
        j += 1
    return j < k and toks[j] in SWITCHES


def _keep_font_group_braces(toks, i):
    """Keep ``{ \\cal X }`` braces only when ``{`` is a real command argument.

    A preceding ``}`` is an argument boundary only when it closed the first
    ``{...}`` of a 2-arg command (``\\frac { a } { \\cal H }``). After a
    script or a completed ``\\frac { a } { b }``, the braces are grouping only.
    """
    if i == 0 or toks[i - 1] != "}":
        return True
    open_idx = _matching_open(toks, i - 1)
    if open_idx is None or open_idx == 0:
        return False
    return toks[open_idx - 1] in TWO_ARG_COMMANDS


def _switches(toks):
    """Rewrite old-style font switches without stealing outer argument braces.

    ``{ \\cal H }`` -> ``{ \\mathcal { H } }`` (bare braces are dropped later).
    ``\\hat { \\cal H }`` -> ``\\hat { \\mathcal { H } }``.
    ``^ { \\cal F }`` -> ``^ { \\mathcal { F } }``.
    ``\\frac { a } { b } { \\cal H }`` -> ``\\frac { a } { b } \\mathcal { H }``.
    ``\\cal H`` -> ``\\mathcal { H }``.
    """
    out = []
    i, depth, n = 0, 0, len(toks)
    while i < n:
        t = toks[i]
        if t == "{":
            k = _matching(toks, i)
            if (
                k is not None
                and _font_switch_group(toks, i, k)
                and not _keep_font_group_braces(toks, i)
            ):
                out += _switches(toks[i + 1:k])
                i = k + 1
                continue
            depth += 1
            out.append(t)
            i += 1
            continue
        if t == "}":
            depth = max(0, depth - 1)
            out.append(t)
            i += 1
            continue
        if t in UNWRAP_SWITCHES:
            i += 1
            continue
        if t in SWITCHES:
            cmd = SWITCHES[t]
            i += 1
            group, j = _copy_group(toks, i)
            if group is not None:
                out += [cmd] + _switches(group)
                i = j
                continue
            if depth > 0:
                rest, d, j = [], depth, i
                while j < n:
                    if toks[j] == "{":
                        d += 1
                    elif toks[j] == "}":
                        d -= 1
                        if d < depth:
                            break
                    rest.append(toks[j])
                    j += 1
                out += [cmd] + _wrap_arg(_switches(rest))
                i = j
                continue
            atom, j = _next_atom(toks, i)
            out += [cmd] + _wrap_arg(_switches(atom))
            i = j
            continue
        out.append(t)
        i += 1
    return out


def _dots(toks):
    out = []
    for t in toks:
        if t == "." and len(out) >= 2 and out[-1] == "." and out[-2] == ".":
            out[-2:] = ["\\ldots"]
            continue
        out.append(t)
    return out


def _drop_and_unwrap(toks):
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in DROP:
            i += 1
            continue
        if t in DROP_WITH_ARG or t in UNWRAP:
            j = i + 1
            if j < len(toks) and toks[j] == "{":
                k = _matching(toks, j)
                if k is not None:
                    inner = [] if t in DROP_WITH_ARG else toks[j + 1:k]
                    toks = toks[:i] + inner + toks[k + 1:]
                    continue
            i += 1  # bare \rm etc.
            continue
        out.append(SYNONYMS.get(t, t))
        i += 1
    return out


# commands that take braced arguments (number of arguments)
ARG_COMMANDS = {
    "\\frac": 2, "\\binom": 2, "\\overset": 2, "\\underset": 2, "\\stackrel": 2,
    "\\sqrt": 1, "\\mathbf": 1, "\\mathbb": 1, "\\mathcal": 1, "\\mathfrak": 1,
    "\\mathsf": 1, "\\mathtt": 1, "\\mathscr": 1, "\\textbf": 1, "\\bar": 1,
    "\\hat": 1, "\\tilde": 1, "\\vec": 1, "\\dot": 1, "\\ddot": 1, "\\check": 1,
    "\\breve": 1, "\\acute": 1, "\\grave": 1, "\\overline": 1, "\\underline": 1,
    "\\widehat": 1, "\\widetilde": 1, "\\overrightarrow": 1, "\\overleftarrow": 1,
    "\\underbrace": 1, "\\overbrace": 1, "\\pmod": 1, "\\begin": 1, "\\end": 1,
}
# 2-arg commands, including frac synonyms still present when _switches runs
TWO_ARG_COMMANDS = {
    "\\frac", "\\dfrac", "\\tfrac", "\\cfrac", "\\binom",
    "\\overset", "\\underset", "\\stackrel",
}


def _brace_args(toks):
    """\\bar x -> \\bar { x }, \\frac 1 2 -> \\frac { 1 } { 2 }."""
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        out.append(t)
        i += 1
        if t in ARG_COMMANDS:
            if t == "\\sqrt" and i < len(toks) and toks[i] == "[":
                k = i
                while k < len(toks) and toks[k] != "]":
                    k += 1
                out += toks[i:k + 1]
                i = k + 1
            for _ in range(ARG_COMMANDS[t]):
                if i >= len(toks):
                    break
                if toks[i] == "{":
                    k = _matching(toks, i)
                    if k is None:
                        break
                    out += toks[i:k + 1]
                    i = k + 1
                else:
                    out += ["{", toks[i], "}"]
                    i += 1
    return out


def _brace_scripts(toks):
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        out.append(t)
        if t in ("^", "_") and i + 1 < len(toks) and toks[i + 1] != "{":
            nxt = toks[i + 1]
            # a script argument is one token, or a command plus its first braced argument
            out += ["{", nxt, "}"]
            i += 2
            continue
        i += 1
    return out


def _drop_bare_groups(toks):
    """Remove {...} pairs that are not an argument of ^, _, a command, or a
    previous group (second argument of \\frac, \\sqrt[n]{..})."""
    keep = [True] * len(toks)
    stack = []
    for i, t in enumerate(toks):
        if t == "{":
            prev = toks[i - 1] if i else ""
            is_arg = prev in ("^", "_", "}", "]") or prev in ARG_COMMANDS
            stack.append((i, is_arg))
        elif t == "}" and stack:
            j, is_arg = stack.pop()
            if not is_arg:
                keep[i] = keep[j] = False
    return [t for t, k in zip(toks, keep) if k]


def normalize(s):
    s = strip_wrappers(s)
    toks = tokenize(s)
    toks = _switches(toks)
    toks = _drop_and_unwrap(toks)
    toks = _dots(toks)
    toks = _brace_args(toks)
    toks = _brace_scripts(toks)
    prev = None
    while prev != toks:
        prev, toks = toks, _drop_bare_groups(toks)
    # empty groups left after dropping spacing: x^{} is rare, {} alone is noise
    out = []
    for t in toks:
        if t == "}" and out and out[-1] == "{" and (len(out) < 2 or out[-2] not in ("^", "_")):
            out.pop()
            continue
        out.append(t)
    return out


def to_string(s):
    return " ".join(normalize(s))
