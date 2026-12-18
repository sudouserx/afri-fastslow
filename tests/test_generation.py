from fastslow.backends.mock_backend import MockBackend
from fastslow.generation import generate_answers

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}


def _units(n=40, lang="eng"):
    return [{"message": f"Solve [{lang}] {i} plus 3 plus 4", "gold": i + 7, "lang": lang, "id": i,
             "seed_key": ("t", lang, i, 0)} for i in range(n)]


def test_budget_forcing_respects_budget_and_marks_forced_stops():
    b = MockBackend()
    rows = generate_answers(b, _units(), mode="budget", sampling_off=SAMPLING, sampling_think=SAMPLING,
                            off_max_tokens=64, answer_max_tokens=32, budget_tokens=100)
    assert all(r["thinking_tokens"] <= 100 for r in rows)
    forced = [r for r in rows if r["forced_stop"]]
    natural = [r for r in rows if not r["forced_stop"]]
    assert forced and natural
    assert all("</think>" in r["text"] for r in rows)        # every answer follows a closed reasoning block
    assert all(r["parse_method"] != "none" for r in rows)


def test_off_mode_has_no_reasoning_tokens():
    rows = generate_answers(MockBackend(), _units(10), mode="off", sampling_off=SAMPLING, sampling_think=SAMPLING,
                            off_max_tokens=64, answer_max_tokens=32)
    assert all(r["thinking_tokens"] == 0 and not r["forced_stop"] for r in rows)


def test_generation_is_reproducible():
    kw = dict(mode="budget", sampling_off=SAMPLING, sampling_think=SAMPLING, off_max_tokens=64,
              answer_max_tokens=32, budget_tokens=150)
    a = generate_answers(MockBackend(), _units(15), **kw)
    b = generate_answers(MockBackend(), _units(15), **kw)
    assert [r["text"] for r in a] == [r["text"] for r in b]
