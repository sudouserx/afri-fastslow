#!/usr/bin/env python3
"""Tokenizer 'fertility': how many tokens the SAME AfriMGSM question costs per language,
for several tokenizers. CPU only, no GPU needed - run it on your laptop.

This is the RQ3 background figure: if a script like Ge'ez is split into many more
tokens, every thinking step costs more in that language.

Example:
  python fertility.py --langs eng,amh,orm,hau,swa,yor --out results/fertility
Tokenizers that fail to load (gated, renamed, no internet) are skipped with a warning.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from fastslow.data import LANG_NAMES, load_items, parse_langs

DEFAULT_TOKENIZERS = [
    "Qwen/Qwen3-8B",                              # the model in the main experiment
    "openai-community/gpt2",                      # English-centric baseline
    "FacebookAI/xlm-roberta-base",                # massively multilingual
    "google-bert/bert-base-multilingual-cased",   # mBERT
    "castorini/afriberta_large",                  # African-centric vocabulary
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="eng,amh,orm,hau,swa,yor")
    ap.add_argument("--tokenizers", default=",".join(DEFAULT_TOKENIZERS))
    ap.add_argument("--ref_lang", default="eng")
    ap.add_argument("--out", default="results/fertility")
    ap.add_argument("--dataset_path", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    langs = parse_langs(args.langs)
    items = pd.DataFrame(load_items(langs, dataset_path=args.dataset_path))
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for name in [t.strip() for t in args.tokenizers.split(",") if t.strip()]:
        try:
            tok = AutoTokenizer.from_pretrained(name)
        except Exception as e:  # gated / missing / offline
            print(f"[skip] {name}: {type(e).__name__}: {str(e)[:120]}")
            continue
        counts = items.assign(tokens=[len(tok.encode(q, add_special_tokens=False)) for q in items["question"]])
        ref = counts[counts["lang"] == args.ref_lang].set_index("id")["tokens"]
        for lang in langs:
            c = counts[counts["lang"] == lang].set_index("id")["tokens"]
            ratio = (c / ref.reindex(c.index)).dropna()
            rows.append({"tokenizer": name, "lang": lang, "language": LANG_NAMES.get(lang, lang),
                         "mean_tokens": c.mean(), "ratio_vs_ref": ratio.mean() if len(ratio) else np.nan,
                         "chars_per_token": counts[counts["lang"] == lang]["question"].str.len().sum() / c.sum()})
        print(f"[ok] {name}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "fertility.csv"), index=False)
    if len(df):
        wide = df.pivot(index="language", columns="tokenizer", values="ratio_vs_ref")
        wide = wide.reindex([LANG_NAMES.get(l, l) for l in langs])
        with open(os.path.join(args.out, "fertility.md"), "w", encoding="utf-8") as f:
            f.write(f"# Tokens per question relative to {LANG_NAMES.get(args.ref_lang)} (same questions)\n\n")
            cols = list(wide.columns)
            f.write("| Language | " + " | ".join(c.split("/")[-1] for c in cols) + " |\n")
            f.write("|---|" + "|".join("---" for _ in cols) + "|\n")
            for lang, r in wide.iterrows():
                f.write(f"| {lang} | " + " | ".join(f"{v:.2f}×" if pd.notna(v) else "–" for v in r) + " |\n")
        print(wide.round(2).to_string())
    print(f"\nWrote {args.out}/fertility.csv and fertility.md")


if __name__ == "__main__":
    main()
