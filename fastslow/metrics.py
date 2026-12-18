"""Reference-based measures of how faithfully a question was rendered in English.

* chrF++ (sacrebleu, character n-grams with word bigrams) between a translation and the
  human English question. Language-independent on the source side, so it is the primary
  comprehension score.
* Number transfer: the share of the English question's numbers that appear in the
  translation (multiset match).
* COMET-22 (Unbabel/wmt22-comet-da), run separately with ``fastslow comet``. It encodes
  the source with XLM-R, so scores are flagged unreliable for languages XLM-R does not cover.
"""
from __future__ import annotations

import collections
from typing import Dict, List, Optional

from . import languages as L
from .io import ResultPaths, append_jsonl, read_jsonl
from .parse import number_strings


def chrf(hypothesis: str, reference: str) -> float:
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2).sentence_score(hypothesis or "", [reference]).score


def number_transfer(hypothesis: str, reference: str) -> Optional[float]:
    ref = collections.Counter(n.replace(",", "") for n in number_strings(reference))
    if not ref:
        return None
    hyp = collections.Counter(n.replace(",", "") for n in number_strings(hypothesis))
    return sum(min(c, hyp[n]) for n, c in ref.items()) / sum(ref.values())


def comet_scores(triples: List[Dict[str, str]], model_name: str = "Unbabel/wmt22-comet-da",
                 batch_size: int = 64, gpus: int = 1) -> List[float]:
    from comet import download_model, load_from_checkpoint

    model = load_from_checkpoint(download_model(model_name))
    return list(model.predict(triples, batch_size=batch_size, gpus=gpus).scores)


def run_comet(results_dir: str, sources: Dict[str, Dict[int, Dict]], english: Dict[int, Dict],
              gpus: int = 1, batch_size: int = 64) -> int:
    """Score every comprehension-probe output and NLLB forward translation with COMET-22.

    ``sources``: {lang: {id: item}} of original questions. Writes ``metrics/comet.jsonl``.
    """
    import glob
    import os

    paths = ResultPaths(results_dir)
    out_path = paths.metrics("comet")
    done = {(r["owner"], r["task"], r["lang"], r["id"]) for r in read_jsonl(out_path)}
    todo = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*", "*.jsonl"))):
        owner, task = os.path.basename(os.path.dirname(f)), os.path.splitext(os.path.basename(f))[0]
        for r in read_jsonl(f):
            if r.get("type") not in ("comprehension", "nllb") or r.get("direction", "forward") != "forward":
                continue
            key = (owner, task, r["lang"], int(r["id"]))
            if key in done or r["lang"] not in sources or int(r["id"]) not in english:
                continue
            todo.append((key, {"src": sources[r["lang"]][int(r["id"])]["question"], "mt": r["text_en"],
                               "ref": english[int(r["id"])]["question"]}))
    if not todo:
        return 0
    scores = comet_scores([t for _, t in todo], batch_size=batch_size, gpus=gpus)
    rows = [{"owner": k[0], "task": k[1], "lang": k[2], "id": k[3], "comet": s,
             "comet_reliable": L.get(k[2]).xlmr} for (k, _), s in zip(todo, scores)]
    return append_jsonl(out_path, rows)
