# Results

Main model: `qwen3-8b`. Generations analysed: 147850.

Effects are in percentage points with 95% bootstrap intervals (items, then samples).

## H1: comprehension moderates the thinking gain

- Interaction B50 x comprehension (log-odds per SD of chrF++): +0.001 [-0.113, +0.114], one-sided p = 0.497
- Interaction full x comprehension (log-odds per SD of chrF++): +0.155 [+0.023, +0.288], one-sided p = 0.0109
- Supported at primary level B50: **False** (1250 items, 7500 answers)

## H2: translated input raises the thinking gain

- B50, pooled difference-in-differences: -2.5 pts [-5.0, -0.1], p = 0.982 (1000 items)
  - amh: gain native +2.0, gain NLLB -1.2, difference -3.2 pts [-8.5, +2.2], p = 0.881
  - orm: gain native +0.1, gain NLLB +1.7, difference +1.6 pts [-3.0, +6.2], p = 0.255
  - hau: gain native +4.5, gain NLLB -1.0, difference -5.5 pts [-10.4, -0.7], p = 0.991
  - yor: gain native +1.7, gain NLLB -1.3, difference -3.0 pts [-7.1, +1.1], p = 0.931
- full, pooled difference-in-differences: -0.3 pts [-2.9, +2.2], p = 0.608 (1000 items)
  - amh: gain native +4.0, gain NLLB +1.6, difference -2.4 pts [-7.9, +3.0], p = 0.798
  - orm: gain native +3.7, gain NLLB +5.7, difference +2.0 pts [-3.6, +7.5], p = 0.246
  - hau: gain native +0.9, gain NLLB +2.2, difference +1.3 pts [-3.1, +5.4], p = 0.287
  - yor: gain native +4.1, gain NLLB +1.9, difference -2.2 pts [-6.7, +2.4], p = 0.818
- Supported at B50: **False**
- Without flagged items: supported = False

## H3: naming the language versus a placebo sentence

- off amh (identified 77.6%, prediction equivalent): +0.6 pts [-2.5, +3.6], p = 0.725, 90% interval [-2.1, +3.2] vs +/-5; supported = True
- off orm (identified 10.8%, prediction positive): -0.6 pts [-3.8, +2.4], p = 0.665, Holm p = 0.665; supported = False
- off hau (identified 96.0%, prediction equivalent): +0.7 pts [-1.8, +3.3], p = 0.607, 90% interval [-1.4, +2.8] vs +/-5; supported = True
- off swa (identified 82.4%, prediction equivalent): +8.1 pts [+3.6, +12.7], p = 0.0006, 90% interval [+4.3, +11.9] vs +/-5; supported = False
- off yor (identified 98.0%, prediction equivalent): +1.6 pts [-0.8, +4.1], p = 0.215, 90% interval [-0.4, +3.7] vs +/-5; supported = True
- B50 amh (identified 77.6%, prediction equivalent): +2.0 pts [-2.4, +6.4], p = 0.421, 90% interval [-1.6, +5.6] vs +/-5; supported = False
- B50 orm (identified 10.8%, prediction positive): -2.0 pts [-6.0, +2.0], p = 0.865, Holm p = 0.865; supported = False
- B50 hau (identified 96.0%, prediction equivalent): -0.8 pts [-4.4, +2.8], p = 0.737, 90% interval [-3.6, +2.0] vs +/-5; supported = True
- B50 swa (identified 82.4%, prediction equivalent): +2.4 pts [-3.6, +8.4], p = 0.468, 90% interval [-2.4, +7.2] vs +/-5; supported = False
- B50 yor (identified 98.0%, prediction equivalent): -0.8 pts [-4.4, +2.8], p = 0.748, 90% interval [-4.0, +2.4] vs +/-5; supported = True
- full amh (identified 77.6%, prediction equivalent): +4.8 pts [+0.0, +9.6], p = 0.0598, 90% interval [+0.8, +8.8] vs +/-5; supported = False
- full orm (identified 10.8%, prediction positive): -0.8 pts [-4.8, +3.2], p = 0.672, Holm p = 0.672; supported = False
- full hau (identified 96.0%, prediction equivalent): +0.8 pts [-2.4, +4.0], p = 0.726, 90% interval [-2.0, +3.6] vs +/-5; supported = True
- full swa (identified 82.4%, prediction equivalent): +0.4 pts [-5.2, +6.0], p = 0.948, 90% interval [-4.4, +4.8] vs +/-5; supported = True
- full yor (identified 98.0%, prediction equivalent): -1.6 pts [-5.6, +2.4], p = 0.482, 90% interval [-4.8, +1.6] vs +/-5; supported = True

## H4: African-language training

- Models: qwen3.5-9b vs sunflower-qwen3.5-9b
- comprehension chrf difference: +10.96 chrF [+10.26, +11.66], p = 0.0001
- gain advantage native: +29.0 pts [+25.4, +32.5], p = 0.0001
- advantage native minus nllb: +11.2 pts [+6.9, +15.6], p = 0.0001
- Status: ok; supported = True

## Exploratory

- Spearman correlation of language-level comprehension and thinking gain: rho = 0.28 (p = 0.265, 18 languages)
- Fixed policies (held-out language and items): always_off 19.2% at 464 tokens; always_B50 22.6% at 1564 tokens; always_full 24.4% at 4784 tokens; always_nllb_off 58.9% at 368 tokens; always_nllb_B50 59.0% at 1489 tokens; oracle 69.8% at 424 tokens

Tables: `tables/`. Figures: `figures/`. Full numbers: `results.json`.
