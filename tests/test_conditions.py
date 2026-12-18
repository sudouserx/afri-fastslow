from fastslow.conditions import (PLACEBO_SENTENCE, build_question, numbers_only, plain_hausa_letters,
                                 shuffle_words, strip_yoruba_tones)
from fastslow.prompts import choice_lid_message, task_message

ITEM = {"lang": "yor", "id": 3, "question": "Tọ́mù ní 26 ápù àti rà 11 sí lẹ́yìn.", "gold": 37}


def test_yoruba_tones_removed_dot_below_kept():
    out = strip_yoruba_tones("Tọ́mù ní ápù lẹ́yìn")
    assert out == "Tọmu ni apu lẹyin"


def test_hausa_letters():
    assert plain_hausa_letters("ɗan ƙara ɓata Ɗa") == "dan kara bata Da"


def test_numbers_only_keeps_all_numbers_in_order():
    assert numbers_only(ITEM["question"]) == "26 11"


def test_shuffle_is_deterministic_and_a_permutation():
    a = shuffle_words(ITEM["question"], 1, "yor", 3)
    b = shuffle_words(ITEM["question"], 1, "yor", 3)
    assert a == b
    assert sorted(a.split()) == sorted(ITEM["question"].split())


def test_tags_change_only_the_preamble():
    correct = build_question("tag_correct", ITEM, tag_name="Yoruba")
    placebo = build_question("tag_placebo", ITEM)
    assert correct["question"] == placebo["question"] == ITEM["question"]
    assert correct["preamble"] == "The following question is written in Yoruba."
    assert placebo["preamble"] == PLACEBO_SENTENCE
    # The two preambles differ only in the final noun phrase.
    assert correct["preamble"].rsplit(" in ", 1)[0] == placebo["preamble"].rsplit(" in ", 1)[0]


def test_prompt_formats_contain_no_digits():
    for fmt in ("p0", "p1", "p2"):
        msg = task_message("Q", "", fmt)
        assert not any(ch.isdigit() for ch in msg)


def test_choice_lid_letters_match_options():
    msg, letters = choice_lid_message("text", ["Amharic", "Oromo", "Hausa"])
    assert letters == ["A", "B", "C"]
    assert "(B) Oromo" in msg
