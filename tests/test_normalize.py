from mathocr.normalize import to_string
from mathocr.metrics import score_pairs


def same(a, b):
    assert to_string(a) == to_string(b), (to_string(a), to_string(b))


def test_spacing_conventions_agree():
    # im2latex style vs MathWriting style
    same(r"\frac { d } { d t } E ( q )", r"\frac{d}{dt}E(q)")


def test_wrappers_and_spacing_dropped():
    same(r"\[\log(z \log z)\]", r"\log ( z\,\log z )")
    same(r"$x^2 + y^2 \; = \quad 1$", r"x^{2}+y^{2}=1")


def test_synonyms_and_sizing():
    same(r"a \le b \to c", r"a\leq b\rightarrow c")
    same(r"\left( \dfrac{1}{2} \right)", r"(\frac{1}{2})")


def test_bare_groups_dropped_but_arguments_kept():
    same(r"{ \frac { 1 } { L ^ { 2 } } }", r"\frac{1}{L^2}")
    assert to_string(r"\sqrt[3]{x}") == r"\sqrt [ 3 ] { x }"
    assert to_string(r"\mathbb{R}") == r"\mathbb { R }"


def test_font_wrappers_unwrapped():
    same(r"\mathrm{d}x", "dx")
    same(r"\operatorname{sin} x", "sin x")


def test_visible_differences_survive():
    assert to_string("x^2") != to_string("x_2")
    assert to_string(r"\alpha") != to_string(r"a")


def test_scores():
    s = score_pairs([r"\frac{a}{b}", "x^2"], [r"\frac { a } { b }", "x^3"])
    assert s["exact_match"] == 0.5
    assert s["within_1_token"] == 1.0
    assert 0 < s["cer"] < 0.5


def test_old_font_switches_and_dots():
    same(r"{ \bf C } _ { i }", r"\mathbf{C}_i")
    same(r"( r = 1 , . . . , R )", r"(r=1,\ldots,R)")
    same(r"a + \cdots + b", r"a+\dots+b")


def test_braced_font_switches_inside_accents_and_scripts():
    # Training-time bug: _switches() consumed the outer '{' of \hat / ^ / _,
    # producing {\mathcal}{H} which pdflatex rejects.
    assert to_string(r"\hat { \cal H }") == r"\hat { \mathcal { H } }"
    assert to_string(r"\hat { \bf E }") == r"\hat { \mathbf { E } }"
    assert to_string(r"\tilde { \cal H }") == r"\tilde { \mathcal { H } }"
    assert to_string(r"\bar { \bf E }") == r"\overline { \mathbf { E } }"
    assert to_string(r"^ { \cal F }") == r"^ { \mathcal { F } }"
    assert to_string(r"_ { \cal F }") == r"_ { \mathcal { F } }"
    assert to_string(r"x^{ \cal F }") == r"x ^ { \mathcal { F } }"
    assert to_string(r"\mathop \sum \limits ^ { \cal F }") == r"\mathop \sum ^ { \mathcal { F } }"
    same(r"\hat { \cal H }", r"\hat{\mathcal{H}}")
    same(r"\hat { \bf E }", r"\hat{\mathbf{E}}")
    same(r"^ { \cal F }", r"^{\mathcal{F}}")


def test_standalone_and_unbraced_font_switches():
    assert to_string(r"{ \cal H }") == r"\mathcal { H }"
    assert to_string(r"{ \cal { H } }") == r"\mathcal { H }"
    assert to_string(r"\hat { \cal { H } }") == r"\hat { \mathcal { H } }"
    assert to_string(r"\cal H") == r"\mathcal { H }"
    assert to_string(r"\bf E") == r"\mathbf { E }"
    assert to_string(r"\Bbb R") == r"\mathbb { R }"
    assert to_string(r"{ \frak g }") == r"\mathfrak { g }"
    assert to_string(r"\frac { \cal H } { 2 }") == r"\frac { \mathcal { H } } { 2 }"
    assert to_string(r"\frac { 1 } { \cal H }") == r"\frac { 1 } { \mathcal { H } }"
    assert to_string(r"\sqrt { \cal H }") == r"\sqrt { \mathcal { H } }"
    same(r"{ \cal H }", r"\mathcal{H}")
    same(r"\cal H", r"\mathcal{H}")


def test_font_switches_nested_braces_and_group_scope():
    assert to_string(r"{ \cal H + K }") == r"\mathcal { H + K }"
    assert to_string(r"\hat { \cal H + K }") == r"\hat { \mathcal { H + K } }"
    assert to_string(r"{ \cal \hat { H } }") == r"\mathcal { \hat { H } }"
    assert to_string(r"\hat { \mathcal { H } }") == r"\hat { \mathcal { H } }"
    assert to_string(r"{ \boldsymbol x }") == r"\mathbf { x }"
    assert to_string(r"\hat { \boldsymbol x }") == r"\hat { \mathbf { x } }"


def test_unwrap_declaration_font_switches():
    same(r"{ \rm x }", "x")
    same(r"\hat { \rm x }", r"\hat{x}")
    same(r"{ \it x }", "x")
    same(r"{ \sf x }", "x")
    same(r"{ \tt x }", "x")
    same(r"\hat { \sf N }", r"\hat{N}")
    same(r"x_{ \tt i }", r"x_i")


def test_font_switch_groups_after_scripts_and_completed_fracs_drop_outer_braces():
    assert to_string(r"\frac { d } { d s } { \bf C } _ { i }") == (
        r"\frac { d } { d s } \mathbf { C } _ { i }"
    )
    assert to_string(r"L ^ { \Lambda } { \bf T } _ { \Lambda }") == (
        r"L ^ { \Lambda } \mathbf { T } _ { \Lambda }"
    )
    assert to_string(r"\eta _ { \mu \rho } { \cal X } _ { \sigma } ^ { T }") == (
        r"\eta _ { \mu \rho } \mathcal { X } _ { \sigma } ^ { T }"
    )
    assert to_string(r"x ^ { L ( 0 ) } { \cal Y }") == r"x ^ { L ( 0 ) } \mathcal { Y }"
    assert to_string(r"l _ { \mathrm { P } } ^ { 2 } { \cal Q } _ { \mu , \nu }") == (
        r"l _ { P } ^ { 2 } \mathcal { Q } _ { \mu , \nu }"
    )
    same(r"\frac { d } { d s } { \bf C }_i", r"\frac{d}{ds}\mathbf{C}_i")
    same(r"L^{\Lambda}{\bf T}_{\Lambda}", r"L^{\Lambda}\mathbf{T}_{\Lambda}")


def test_font_switch_groups_keep_braces_for_true_second_arguments():
    assert to_string(r"\frac { 1 } { \cal H }") == r"\frac { 1 } { \mathcal { H } }"
    assert to_string(r"\overset { \sim } { \bf A }") == r"\overset { \sim } { \mathbf { A } }"
    assert to_string(r"\binom { n } { \cal K }") == r"\binom { n } { \mathcal { K } }"
    assert to_string(r"\dfrac { 1 } { \cal H }") == r"\frac { 1 } { \mathcal { H } }"
    assert to_string(r"\stackrel { \sim } { \cal A }") == r"\stackrel { \sim } { \mathcal { A } }"
    same(r"\frac{1}{\cal H}", r"\frac{1}{\mathcal{H}}")
    same(r"\overset{\sim}{\bf A}", r"\overset{\sim}{\mathbf{A}}")


def test_existing_font_switch_argument_cases_still_hold():
    assert to_string(r"\hat { \cal H }") == r"\hat { \mathcal { H } }"
    assert to_string(r"^ { \cal F }") == r"^ { \mathcal { F } }"
    assert to_string(r"_ { \bf x }") == r"_ { \mathbf { x } }"
    assert to_string(r"{ \cal H }") == r"\mathcal { H }"
    assert to_string(r"\frac { \cal H } { 2 }") == r"\frac { \mathcal { H } } { 2 }"
    assert to_string(r"\sqrt { \cal H }") == r"\sqrt { \mathcal { H } }"


def test_valid_font_commands_are_unchanged_by_normalize():
    assert to_string(r"\mathcal{H}") == r"\mathcal { H }"
    assert to_string(r"\mathbf{E}") == r"\mathbf { E }"
    assert to_string(r"\mathbb{R}") == r"\mathbb { R }"
    assert to_string(r"\mathfrak{g}") == r"\mathfrak { g }"
    assert to_string(r"\hat{\mathcal{H}}") == r"\hat { \mathcal { H } }"
    # already-correct modern forms must not be rewritten into broken groups
    assert "{ \\mathcal } {" not in to_string(r"\hat { \cal H }")
    assert "{ \\mathbf } {" not in to_string(r"\hat { \bf E }")


def test_command_arguments():
    same(r"R _ { \alpha { \bar { \beta } } }", r"R_{\alpha\bar\beta}")
    same(r"\frac12", r"\frac{1}{2}")
    same(r"\sqrt[n]x", r"\sqrt[n]{x}")


def test_pen_ambiguous_accents():
    same(r"\bar{R}", r"\overline{R}")
    same(r"\widehat{x}", r"\hat x")
