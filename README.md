# Voices of the Hills
### Low Resource Neural Machine Translation for an Undocumented Pahari Dialect via Transfer Learning

## Overview
Pahari dialects of Himachal Pradesh change roughly every 20 km. Mandiali, my
native dialect (spoken in and around Mandi district), has no public parallel
corpus. This project translates **Hindi to Mandiali** by fine-tuning the
multilingual NLLB-200 model in two stages: first on a large, noisy corpus of
a related dialect (Kangri), then on a very small, hand-built Mandiali dataset.

This is a pilot study built as an internship project, not a finished system.

## Approach
1. **Base model:** `facebook/nllb-200-distilled-600M`
2. **Stage A (Pahari adaptation):** fine-tune on ~22,000 cleaned Hindi-Kangri
   sentence pairs, in both directions
3. **Stage C (Mandiali fine-tuning):** continue on 58 Hindi-Mandiali pairs,
   choosing the best epoch by loss on 10 development pairs
4. **Evaluation:** chrF++ on a held-out test set of 30 Mandiali sentences,
   with bootstrap confidence intervals

NLLB has no language code for Kangri or Mandiali, so `npi_Deva` (Nepali,
Devanagari) is used as the target-language label for Pahari output. This is a
design choice, not a claim that Mandiali is Nepali.

The Kangri corpus audit also fixed misaligned files, ~1,800 untranslated
copies, numbering noise, train/test overlap and ~150 rows with swapped
Hindi/Kangri columns.

## Data
| Dataset | Description | In this repo? |
|---|---|---|
| `mandiali_gold.csv` | Hindi-Mandiali sentence pairs (98 usable of 100) | Yes |
| Hindi-Kangri corpus | Public parallel corpus used for Stage A | No, the notebook downloads it |

**Mandiali data:** 100 short Hindi sentences (4-12 words) were randomly
sampled from the cleaned Kangri corpus. I translated them into Mandiali as a
native speaker, meaning-for-meaning rather than word-for-word. I typed
Mandiali in Roman letters, an AI assistant converted it to Devanagari using
rules I confirmed, and I reviewed every converted sentence. Two rows turned
out to be corpus rows whose Hindi side was already Pahari and were excluded.
Split: 58 train / 10 dev / 30 test.

**Kangri corpus:** Chauhan et al., "Monolingual and Parallel Corpora for
Kangri Low Resource Language", arXiv:2103.11596, 2021.
Corpus: https://github.com/chauhanshweta/Kangri_corpus

## Results
**Stage A** (official 500-sentence Kangri test set)

| Direction | chrF++ | BLEU |
|---|---|---|
| Hindi to Kangri | 36.0 | 11.5 |
| Kangri to Hindi | 45.0 | 25.8 |

**Stage C** (30-sentence Mandiali test set)

| System | chrF++ | 95% CI |
|---|---|---|
| S0: copy the Hindi input | 28.3 | 24.4 - 32.3 |
| S1: Kangri-adapted model, no Mandiali training | 29.6 | 25.8 - 33.7 |
| S2: base NLLB + Mandiali pairs only | 22.1 | 18.4 - 26.2 |
| **S3: Kangri stage + Mandiali (full)** | **35.0** | 30.3 - 39.8 |

Neither ingredient works alone; together they beat every alternative in all
1,000 paired bootstrap resamples. The model learns Pahari function words and
verb endings, but recovers only about a quarter of the Mandiali-specific
vocabulary (38 of 152 reference words), and some Kangri forms leak into its
output.

## How to run
1. Open `voices_of_the_hills.ipynb` in Google Colab (free T4 GPU is enough)
2. Upload `mandiali_gold.csv` to the Colab session
3. Run all cells top to bottom

## Limitations
- Pilot scale: 30 test sentences, so the intervals reflect sentence sampling only
- One annotator and one training run per model
- No control for the extra training volume in Stage A, so the gain may come from
  relatedness or from any intermediate training
- I wrote Mandiali while looking at the Hindi, which may bias wording toward Hindi
- No standard Mandiali spelling exists, which lowers all overlap metrics
- Native-speaker judgement of the outputs is planned but not yet included

## Author
Mitali (Moo), B.Tech CSE (AI/ML), Amity University Punjab
