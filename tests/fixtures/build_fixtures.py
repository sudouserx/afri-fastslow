"""Build the synthetic AfriMGSM-format fixtures used by the tests.

Each language gets N items. Item i is the same "problem" in every language: three
numbers whose sum is the gold answer. A marker such as ``[amh]`` lets the mock backend
recognise the language. Yoruba items carry tone marks and Hausa items hooked letters so
that the orthography condition has something to change. Run from the repository root:

    python tests/fixtures/build_fixtures.py
"""
import json
import os
import random

LANGS = ["eng", "fra", "amh", "ewe", "hau", "ibo", "kin", "lin", "lug", "orm", "sna", "sot",
         "swa", "twi", "vai", "wol", "xho", "yor", "zul"]
WORDS = {
    "eng": ["Tom", "has", "apples", "and", "buys", "more", "then", "finds", "How", "many"],
    "yor": ["Tọ́mù", "ní", "ápù", "àti", "rà", "sí", "lẹ́yìn", "rí", "Mélòó", "ni"],
    "hau": ["Tom", "yana", "da", "ɗan", "ya", "ƙara", "sannan", "ɓata", "Nawa", "ne"],
    "amh": ["ቶም", "አለው", "ፖም", "እና", "ገዛ", "ተጨማሪ", "ከዚያ", "አገኘ", "ስንት", "ናቸው"],
}
N = 25
OUT = os.path.join(os.path.dirname(__file__), "afrimgsm")
FLORES = os.path.join(os.path.dirname(__file__), "flores")


def words_for(lang):
    if lang in WORDS:
        return WORDS[lang]
    rng = random.Random(lang)
    return ["".join(rng.choice("abcdefgiklmnoprstuwyz") for _ in range(rng.randint(3, 7))) for _ in range(10)]


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FLORES, exist_ok=True)
    nums = [(random.Random(i).randint(2, 40), random.Random(i + 100).randint(2, 40),
             random.Random(i + 200).randint(2, 40)) for i in range(N)]
    for lang in LANGS:
        w = words_for(lang)
        with open(os.path.join(OUT, f"{lang}.jsonl"), "w", encoding="utf-8") as f:
            for i, (a, b, c) in enumerate(nums):
                q = (f"[{lang}] {w[0]} {w[1]} {a} {w[2]} {w[3]} {w[4]} {b} {w[5]} {w[6]} {w[7]} {c}. "
                     f"{w[8]} {w[2]} {w[9]}?")
                f.write(json.dumps({"question": q, "answer": None, "answer_number": a + b + c},
                                   ensure_ascii=False) + "\n")
        with open(os.path.join(FLORES, f"{lang}.jsonl"), "w", encoding="utf-8") as f:
            for i in range(N):
                f.write(json.dumps({"text": f"[{lang}] " + " ".join(w[(i + k) % 10] for k in range(6))},
                                   ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
