# Using CaPT with BanglaNLG (BanglaT5 + BNLG Benchmark)

> **Related docs:** [gaps.md](gaps.md) lists the research gaps, [my-idea.md](my-idea.md) is the multimodal project idea, and [document.md](document.md) explains the code.
> **Source paper:** [BanglaNLG.pdf](../BanglaNLG.pdf) (Bhattacharjee et al., 2022, arXiv:2205.11081)

---

## Table of Contents

1. [Short Answer](#1-short-answer)
2. [Why It Works](#2-why-it-works)
3. [Risks to Plan For](#3-risks-to-plan-for)
4. [Code Changes Needed](#4-code-changes-needed)
5. [Suggested Plan](#5-suggested-plan)

---

## 1. Short Answer

**Yes, it is technically possible, but there are a few things to watch out for.** BanglaT5 can be loaded into the CaPT code without architecture changes, and the BNLG tasks are all text-to-text generation. The main risks are that BanglaT5 was pretrained only on span corruption, that it is weak in English, and that the training script only supports SuperGLUE.

[Back to top](#table-of-contents)

---

## 2. Why It Works

### The model fits

BanglaT5 (`csebuetnlp/banglat5`) is a standard T5-base encoder-decoder:

- 12 layers, 12 attention heads, 768 hidden size, 2048 feed-forward size
- Gated-GELU (GEGLU) feed-forward
- 247M parameters, 32k SentencePiece vocabulary (Bangla)

It loads into `T5ForConditionalGeneration`, so the CaPT encoder capsule in [modeling_t5.py](../CaPT/transformers/models/t5/modeling_t5.py#L663-L690) works as it is:

```
capsule = soft_prompt + mean(hidden_states)    # added at every encoder layer
```

### The datasets are all text-to-text generation

This is T5's native format.

| Task | Dataset | Train / Dev / Test | Metric | Fit for CaPT |
|---|---|---|---|---|
| Abstractive summarization | XL-Sum (bn) | 8,102 / 1,012 / 1,012 | ROUGE-2 | **Good**: Bangla→Bangla, small enough for Colab |
| Question answering | BQA / TyDiQA (bn) | 127,771 / 2,502 / 2,504 | F1 / EM | **Good**: Bangla→Bangla, short outputs |
| Machine translation bn↔en | BanglaNMT | 2,751,315 / 598 / 1,000 | SacreBLEU | **Risky** (see [Risks](#3-risks-to-plan-for)) |

### Full fine-tuning results from the paper (Table 2)

| Model | Params | MT (bn→en / en→bn) | ATS (ROUGE-2) | QA (EM / F1) | BNLG Score |
|---|---|---|---|---|---|
| mT5 (base) | 582M | 36.6 / 22.5 | 10.27 | 58.95 / 65.32 | 38.73 |
| BanglaT5 | 247M | 38.8 / 25.2 | 13.66 | 68.49 / 74.77 | 44.18 |

These are the **upper-bound reference scores** for CaPT.

[Back to top](#table-of-contents)

---

## 3. Risks to Plan For

### Risk 1: The pretraining objective

- CaPT's T5 results use `t5-base`, which was **multitask-pretrained on supervised tasks, including SuperGLUE itself**.
- BanglaT5 was trained **only on span corruption**.
- Lester et al. (2021) found that prompt tuning on span-corruption-only T5 performs poorly at base size unless the model gets extra LM adaptation.
- **Expect a large gap to full fine-tuning.** A single vector will likely score well below the paper's 13.66 ROUGE-2.
- **Action:** run a quick sanity check on XL-Sum first.

### Risk 2: English is weak in BanglaT5

- Its 32k vocabulary was trained almost entirely on Bangla.
- Full fine-tuning can learn English, but a **frozen model plus one vector per layer cannot**.
- That is why bn↔en MT is the weakest task here.
- 2.75M training pairs is also too much for free Colab, so you would have to subsample.

### Risk 3: The CaPT script only handles SuperGLUE

[train_t5.py](../CaPT/capt/train_t5.py) is built for classification-style SuperGLUE tasks. See [Code Changes Needed](#4-code-changes-needed).

### Risk 4: Learning rate

- `lr=1` (in [train.sh](../CaPT/train.sh)) was tuned for `t5-base`.
- Prompt tuning on non-English T5 models is known to be unstable, so **do a small learning-rate sweep**.

### Risk 5: Padding in the capsule (Gap 11)

- The capsule's mean includes padding tokens ([Gap 11](gaps.md#gap-11-mean-pooling-is-very-simple-and-it-includes-padding)).
- XL-Sum articles vary a lot in length, so a **masked mean** matters more here than on SuperGLUE.

[Back to top](#table-of-contents)

---

## 4. Code Changes Needed

| What | Where | Change |
|---|---|---|
| Dataset loading | `prepare_dataset` ([train_t5.py:431](../CaPT/capt/train_t5.py#L431)) | Only knows SuperGLUE names. Add loaders for XL-Sum (bn), BQA, and optionally BanglaNMT. |
| Generation length | `evaluate_epoch` ([train_t5.py:372](../CaPT/capt/train_t5.py#L372)) | `max_new_tokens=10` is too short. Summarization needs roughly 64–128 tokens. |
| Decoding | `evaluate_epoch` ([train_t5.py:372](../CaPT/capt/train_t5.py#L372)) | Match the paper: beam size 5, length penalty 0.6, no repeated trigrams (`no_repeat_ngram_size=3`). Use greedy decoding for QA. |
| Metrics | `score` ([train_t5.py:403](../CaPT/capt/train_t5.py#L403)) | Add ROUGE-2 with the multilingual Bangla stemmer ([xl-sum multilingual_rouge_scoring](https://github.com/csebuetnlp/xl-sum/tree/master/multilingual_rouge_scoring)), F1/EM for QA, and SacreBLEU for MT. |
| Masked mean | `CaPT._compress_sequence` ([modeling_t5.py:663](../CaPT/transformers/models/t5/modeling_t5.py#L663)) | Average only real tokens, ignoring padding. |
| Model / tokenizer | `--model_name_or_path`, `--tokenizer_name_or_path` | `csebuetnlp/banglat5`. Use the paper's normalizer ([csebuetnlp/normalizer](https://github.com/csebuetnlp/normalizer)) on the input text. |

[Back to top](#table-of-contents)

---

## 5. Suggested Plan

1. **Start with XL-Sum + BanglaT5 + CaPT** (encoder capsule, masked mean).
2. Compare against:
   - plain prompt tuning (length 20),
   - the paper's full fine-tuning score (13.66 ROUGE-2).
3. **Add QA (BQA) next.**
4. **Leave MT out**, or treat it as optional with a subsample, because of Risk 2.
5. **BanglaParaphrase** ([BanglaParaphrase.pdf](../BanglaParaphrase.pdf)) is also Bangla→Bangla, so it fits as well as XL-Sum and can be a second task.

**Gaps covered** (same as the BVG idea in [my-idea.md](my-idea.md), but without needing images):

| Gap | How |
|---|---|
| [Gap 6](gaps.md#gap-6-only-classification-tasks-are-tested): only classification tasks | Summarization and QA are generation tasks. |
| [Gap 9](gaps.md#gap-9-only-english-in-domain-data): only English data | Bangla, a low-resource language. |
| [Gap 11](gaps.md#gap-11-mean-pooling-is-very-simple-and-it-includes-padding): mean pooling includes padding | Masked mean. |

[Back to top](#table-of-contents)
