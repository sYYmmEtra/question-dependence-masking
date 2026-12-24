import pytest

from qdmask import answer, errors, stats


@pytest.mark.parametrize(
    "text,pred,fmt",
    [
        ("He sold 48+24 = 72 clips.\n#### 72", "72", True),
        ("... #### $1,250.", "1250", True),
        ("#### -3", "-3", True),
        ("So the answer is 18 dollars.", "18", False),
        ("no numbers here", None, False),
        ("#### seventy", None, False),
    ],
)
def test_extract_gsm8k(text, pred, fmt):
    assert answer.extract_gsm8k(text) == (pred, fmt)


def test_gsm8k_correct():
    assert answer.gsm8k_correct("72", "72")
    assert answer.gsm8k_correct("72.0", "72")
    assert not answer.gsm8k_correct("71", "72")
    assert not answer.gsm8k_correct(None, "72")


def test_math():
    assert answer.extract_math("blah \\boxed{\\frac{1}{2}} done") == ("\\frac{1}{2}", True)
    assert answer.extract_math("x = 3\n#### 3\nmore") == ("3", True)
    assert answer.math_correct("\\frac{1}{2}", "\\frac12") or answer.math_correct("\\frac{1}{2}", "\\frac{1}{2}")
    assert answer.math_correct("0.5", "\\frac{1}{2}")
    assert answer.math_correct("\\left( 3, \\frac{\\pi}{2} \\right)", "\\left( 3, \\frac{\\pi}{2} \\right)")
    assert not answer.math_correct("2", "3")
    assert not answer.math_correct(None, "3")

    # SmallMath answers are integers; GSM8K-trained models write thousands separators and leading zeros
    assert answer.math_correct("1,234", "1234") and answer.math_correct("$1{,}234$", "1234")
    assert answer.math_correct("083", "83") and answer.math_correct("17.0", "17")



@pytest.mark.parametrize(
    "pred,gold",
    [
        ("(5,∞)", "(5,\\infty)"),
        ("(3, pi/2)", "\\left( 3, \\frac{\\pi}{2} \\right)"),
        ("137 1/2", "137 \\frac{1}{2}"),
        ("-pi/6", "-\\frac{\\pi}{6}"),
        ("(-∞, 2) ∪ (3, ∞)", "(-\\infty, 2) \\cup (3, \\infty)"),
        ("3√13", "3\\sqrt{13}"),
        ("(-sqrt(3), sqrt(3))", "(-\\sqrt{3}, \\sqrt{3})"),
        ("288pi", "288 \\pi"),
        ("cotx", "\\cot x"),
        ("(16/49, 48/49, 24/49)", "\\begin{pmatrix} 16/49 \\\\ 48/49 \\\\ 24/49 \\end{pmatrix}"),
    ],
)
def test_math_accepts_plain_text_notation(pred, gold):
    pytest.importorskip("math_verify")
    assert answer.math_correct(pred, gold)


@pytest.mark.parametrize(
    "pred,gold",
    [
        ("50\\pi", "50"), ("50/π", "50"), ("60π", "60"), ("18*sqrt(3)/5", "18"), ("-7u + 14", "14"), ("0, 2", "2"),
        ("-5, -4", "-4"), ("40490188", "40490189"), ("(-∞, 2] ∪ [3, ∞)", "(-\\infty, 2) \\cup (3, \\infty)"),
        ("(3/5, 8/3)", "\\left(\\frac{3}{5},\\frac{8}{3}\\right]"), ("11+9a/20", "\\frac{11+9a}{20}"), ("53", "\\sqrt{53}"),
        ("(16/49, 48/49, 23/49)", "\\begin{pmatrix} 16/49 \\\\ 48/49 \\\\ 24/49 \\end{pmatrix}"),
    ],
)
def test_math_rejects_answers_that_only_share_a_number(pred, gold):
    assert not answer.math_correct(pred, gold)


def test_find_equations():
    eqs = errors.find_equations("Natalia sold 48/2 = 24 clips in May. Then 48+24 = 72 clips. She has 3 apples = nothing")
    assert eqs == [("48/2", "24"), ("48+24", "72")]
    eqs = errors.find_equations("Weng earns 12/60 = $0.2 per minute. 0.2 x 50 = $10. 1,000 * 2 = 2,000")
    assert eqs == [("12/60", "$0.2"), ("0.2 * 50", "$10"), ("1000 * 2", "2000")]
    eqs = errors.find_equations("20% * 50 = 10 and (3 + 4) * 2 = 14")
    assert eqs == [("20% * 50", "10"), ("(3 + 4) * 2", "14")]
    eqs = errors.find_equations("So 48/2 = 24. 24 + 3 = 27.")
    assert eqs == [("48/2", "24"), ("24 + 3", "27")]
    # Chained equations are split and checked one by one
    eqs = errors.find_equations("The scroll is 4080 + 4080 / 2 = 4080 + 2040 = 6120 years old.")
    assert eqs == [("4080 + 4080 / 2", "4080 + 2040"), ("4080 + 2040", "6120")]
    # Expressions cut off by a letter variable or a unit are not checked
    assert errors.find_equations("So 143 = 200 - 16 - x and x + 5 = 12") == []
    assert errors.find_equations("There are 60 students x 2/3 = 40 students") == []
    # A non-ASCII letter right after the right-hand side (degenerate models produce such text)
    assert errors.find_equations("3 + 4 = 7é") == [("3 + 4", "7")]
    assert errors.find_equations("2+2 = 4个苹果") == [("2+2", "4")]
    assert errors.find_equations("2*3 = 6 π") == [("2*3", "6")]
    assert errors.find_equations("2*3 = 6 + π") == []


def test_equation_ok():
    assert errors.equation_ok("10/3", "3.33")
    assert errors.equation_ok("2/3", "0.67")
    assert not errors.equation_ok("48/2", "25")
    assert errors.equation_ok("20% * 50", "10")
    assert errors.equation_ok("100 - 15", "85%")        # 85% means 85
    assert errors.equation_ok("1/2 * 1/2", "1/4")       # fraction on the right
    assert errors.equation_ok("2 * 23 - 4", "46 - 4")
    assert not errors.equation_ok("4000 + 2040", "6120")
    assert errors.equation_ok("1/0", "1") is None


def test_classify():
    assert errors.classify("48/2 = 25. #### 25", correct=False, pred="25", finish_reason="stop") == "arithmetic"
    assert errors.classify("48*2 = 96. #### 96", correct=False, pred="96", finish_reason="stop") == "setup"
    assert errors.classify("It is 96. #### 96", correct=False, pred="96", finish_reason="stop") == "unchecked"
    assert errors.classify("48/2 = 24 ...", correct=False, pred="24", finish_reason="length") == "truncated"
    assert errors.classify("nothing", correct=False, pred=None, finish_reason="stop") == "no_answer"
    assert errors.classify("whatever", correct=True, pred="72", finish_reason="stop") == "correct"


def test_mcnemar():
    a = [True] * 10 + [False] * 10
    b = [True] * 10 + [True] * 10
    r = stats.mcnemar_exact(a, b)
    assert r["a_only"] == 0 and r["b_only"] == 10
    assert r["p_value"] == pytest.approx(2 / 2**10)
    assert stats.mcnemar_exact(a, a)["p_value"] == 1.0
    r = stats.mcnemar_exact([True, False, True], [False, True, True])
    assert r["p_value"] == 1.0


def test_pass_at_k_and_majority():
    assert stats.pass_at_k(8, 0, 8) == 0.0
    assert stats.pass_at_k(8, 1, 8) == 1.0
    assert stats.pass_at_k(8, 2, 1) == pytest.approx(0.25)
    assert stats.majority(["3", "4", "3", None]) == "3"
    assert stats.majority([None, None]) is None


def test_half_up():
    from qdmask.stats import half_up

    assert [half_up(x) for x in (3.25, 14.249999999999998, 15.25, 66.94, 0.0)] == ["3.3", "14.3", "15.3", "66.9", "0.0"]
    assert half_up(51.5, 0) == "52"
