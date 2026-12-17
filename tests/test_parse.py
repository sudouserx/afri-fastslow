from fastslow.parse import extract_answer, is_correct, last_boxed, split_thinking


def test_boxed_simple():
    assert extract_answer("so the answer is \\boxed{42}.") == (42.0, "boxed")


def test_last_boxed_wins():
    assert extract_answer("\\boxed{3} wait, actually \\boxed{5}")[0] == 5.0


def test_boxed_nested_and_text():
    assert last_boxed("\\boxed{\\text{18 birr}}") == "\\text{18 birr}"
    assert extract_answer("\\boxed{\\text{18 birr}}")[0] == 18.0


def test_thousands_separators():
    assert extract_answer("\\boxed{1,250}")[0] == 1250.0
    assert extract_answer("\\boxed{1 250}")[0] == 1250.0
    assert extract_answer("Jibu ni 12\u00a0500 shilingi")[0] == 12500.0


def test_decimals_and_negative():
    assert extract_answer("\\boxed{-3.5}")[0] == -3.5
    assert extract_answer("\\boxed{$7.00}")[0] == 7.0


def test_fallback_last_number():
    assert extract_answer("Amsar ita ce 17") == (17.0, "last_number")


def test_unicode_digits():
    assert extract_answer("\\boxed{١٢}")[0] == 12.0  # Arabic-Indic


def test_no_number():
    assert extract_answer("I don't know") == (None, "none")


def test_split_thinking():
    t, a, closed = split_thinking("<think>\nlet me compute 2+2\n</think>\n\nThe answer is \\boxed{4}<|im_end|>")
    assert closed and "2+2" in t and a.endswith("\\boxed{4}")


def test_split_truncated_thinking():
    t, a, closed = split_thinking("<think>loop loop loop \\boxed{9}")
    assert not closed and a == ""
    assert extract_answer(a)[0] is None  # truncated thinking is not scored from its scratchpad


def test_split_no_thinking():
    assert split_thinking("plain \\boxed{1}") == ("", "plain \\boxed{1}", True)


def test_is_correct():
    assert is_correct(15.0, 15.0)
    assert not is_correct(14.0, 15.0)
    assert not is_correct(None, 15.0)
