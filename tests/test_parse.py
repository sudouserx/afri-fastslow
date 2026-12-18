import pytest

from fastslow.parse import extract_answer, is_correct, split_reasoning


@pytest.mark.parametrize("text,expected", [
    ("so the total is \\boxed{42}.", 42),
    ("\\boxed{1,250}", 1250),
    ("\\boxed{\\$18}", 18),
    ("\\boxed{\\frac{2}{3}}", pytest.approx(2 / 3)),
    ("\\boxed{\\dfrac{10}{4}}", 2.5),
    ("first \\boxed{3} then \\boxed{7}", 7),
    ("The answer is 15 apples.", 15),
    ("Jibu ni ١٢", 12),  # Arabic-Indic digits are normalised
])
def test_extract_answer(text, expected):
    pred, _ = extract_answer(text)
    assert pred == expected


def test_non_numeric_fraction_is_unparsed():
    pred, method = extract_answer("\\boxed{\\frac{a}{b}}")
    assert pred is None


def test_no_number():
    assert extract_answer("I cannot tell.") == (None, "none")


def test_split_reasoning():
    reasoning, answer = split_reasoning("<think>a b c</think>\n\nThe answer is \\boxed{5}")
    assert reasoning.strip() == "a b c"
    assert "boxed{5}" in answer
    # Reasoning with no closing tag (truncated) leaves no answer text.
    r, a = split_reasoning("<think>still going")
    assert a.strip() == ""


def test_is_correct():
    assert is_correct(18.0, 18)
    assert not is_correct(None, 18)
    assert not is_correct(17.0, 18)
