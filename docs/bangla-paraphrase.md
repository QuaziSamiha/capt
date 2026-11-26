# Using CaPT with BanglaParaphrase (mT5-small / BanglaT5)

> **Related docs:** [bangla-nlg.md](bangla-nlg.md) covers CaPT with BanglaT5 on the BNLG tasks, [gaps.md](gaps.md) lists the research gaps, [my-idea.md](my-idea.md) is the multimodal project idea, and [document.md](document.md) explains the code.
> **Source paper:** [BanglaParaphrase.pdf](../BanglaParaphrase.pdf) (Akil et al., 2022, arXiv:2210.05109)

---

## Table of Contents

1. [Short Answer](#1-short-answer)
2. [What the Paper Provides](#2-what-the-paper-provides)
3. [Why It Fits CaPT](#3-why-it-fits-capt)
4. [Risks to Plan For](#4-risks-to-plan-for)
5. [Code Changes Needed](#5-code-changes-needed)
6. [Suggested Experiments](#6-suggested-experiments)
7. [To Check Before Starting](#7-to-check-before-starting)

---

## 1. Short Answer

**Yes. This is probably the easiest Bangla generation task to run CaPT on.**

- Both models in the paper (**mT5-small** and **BanglaT5**) are standard T5 encoder-decoders. They load into the CaPT `T5ForConditionalGeneration` with no architecture changes.
- The task is **Bangla sentence → Bangla sentence**. Inputs and outputs are short, so training is cheap compared with summarization.
- The paper gives **full fine-tuning scores** for both models, so CaPT has a clear upper bound to compare against.
- It also gives scores on a **second test set (IndicParaphrase)**, which gives you an out-of-domain test for free.

The main work is in the training script: it only handles SuperGLUE classification, so you need a new data loader, longer generation and paraphrase metrics. The main research risk is that a frozen model with a single vector may just **copy the input sentence**, so you must measure diversity (PINC), not only BLEU.

[Back to top](#table-of-contents)

---

## 2. What the Paper Provides

### Dataset

- Bangla sentences scraped from the RoarBangla website, back-translated through English (5 references each) to create paraphrase candidates.
- Filtered with a 4-stage pipeline:

| Filter | Purpose | Final setting |
|---|---|---|
| PINC | Make the paraphrase different from the source | ≥ 0.76 |
| BERTScore (BanglaBERT embeddings) | Keep the meaning | 0.92 – 0.98 |
| N-gram repetition | Stop the model from repeating itself | N = 2 |
| Punctuation | Drop sentences with no ending punctuation | — |

- **Final size: 466,630 source–target pairs.** Test set: **23,332 pairs**.
- The paper says the split is 80:10:10, but 23,332 is only 5% of 466,630, so check the actual split sizes in the released data (see [Section 7](#7-to-check-before-starting)).
- There is also an **MLM-augmented** version (603,672 pairs). The paper says it is for experiments only and it did not improve scores, so **ignore it**.
- License: **non-commercial**.

### Full fine-tuning results (Table 2)

These are the **upper-bound scores** for CaPT. All numbers are percentages.

| Test set | Model | sacreBLEU | ROUGE-L | PINC | BERTScore | BERT-iBLEU |
|---|---|---|---|---|---|---|
| BanglaParaphrase | mT5-small | 20.9 | 53.57 | 80.5 | 94.20 | 92.67 |
| BanglaParaphrase | BanglaT5 | 32.8 | 63.58 | 74.40 | 94.80 | 92.18 |
| IndicParaphrase | mT5-small | 7.3 | 18.66 | 82.30 | 94.30 | 89.06 |
| IndicParaphrase | BanglaT5 | 11.00 | 19.99 | 74.50 | 94.80 | 87.74 |

### Training and decoding settings used in the paper

| | mT5-small | BanglaT5 |
|---|---|---|
| Epochs | 10–15 | 10 |
| Learning rate | 3e-4 to 1e-3 | 5e-4, warmup ratio 0.1 |
| Decoding | top-k 50 + top-p 0.95 sampling with beam search, then rerank by PINC ≥ 0.74 and highest BERTScore | **beam search, beam size 5** |
| Model selection | best validation sacreBLEU | best validation sacreBLEU |

Use **BanglaT5's simple beam-5 decoding** for every CaPT run. The mT5-small reranking trick is a decoding-time boost that would make the comparison unfair.

[Back to top](#table-of-contents)

---

## 3. Why It Fits CaPT

### The models fit

| Model | Hugging Face ID | Size | Notes |
|---|---|---|---|
| **BanglaT5** (main choice) | `csebuetnlp/banglat5` | 247M (T5-base shape) | Best scores in the paper. Same shape as the `t5-base` used in [train.sh](../CaPT/train.sh). |
| mT5-small | `google/mt5-small` | 300M (most of it is the 250k vocabulary) | Cheaper per layer, but small models are weak at prompt tuning (see [Risk 2](#risk-2-small-models-are-bad-at-prompt-tuning)). |

The CaPT encoder capsule in [modeling_t5.py](../CaPT/transformers/models/t5/modeling_t5.py#L664) works as it is:

```
capsule = soft_prompt + mean(hidden_states)    # added at every encoder layer
```

**Do not use** an already fine-tuned paraphrase checkpoint (for example `csebuetnlp/banglat5_banglaparaphrase`, if it exists) as the frozen base model. It has already learned the task, so the result would say nothing about CaPT. It is only useful as a reference score.

### The task suits a single capsule

- Paraphrasing is a **sentence-level** task. The mean of the token states is a reasonable summary of a single sentence. This works better than for long documents such as XL-Sum, where one average has to cover hundreds of tokens.
- The capsule is **different for every input** (it includes the input mean). Paraphrasing needs the model to rewrite *this* sentence, so an input-aware prompt makes more sense here than one fixed prompt.
- Sentences are short, so `max_length` can drop from 512 to about 128. This makes training much faster than in the SuperGLUE setup.

### Gaps covered

| Gap | How |
|---|---|
| [Gap 6](gaps.md#gap-6-only-classification-tasks-are-tested): only classification tasks | Paraphrasing is a generation task. |
| [Gap 9](gaps.md#gap-9-only-english-in-domain-data): only English, in-domain data | Bangla, plus the IndicParaphrase test set as an out-of-domain test. |
| [Gap 11](gaps.md#gap-11-mean-pooling-is-very-simple-and-it-includes-padding): mean pooling includes padding | Masked mean. Sentence lengths vary, so padding would distort the capsule. |
| [Gap 13](gaps.md#gap-13-t5s-decoder-gets-no-capsule): T5's decoder gets no capsule | Optional: add a decoder capsule and test whether it reduces copying. |

[Back to top](#table-of-contents)

---

## 4. Risks to Plan For

### Risk 1: The model may just copy the input

- This is the **most important risk for paraphrasing**.
- A frozen model with very few trainable parameters can learn the easy shortcut: output the input sentence, or something very close to it.
- Copying still gets a **decent sacreBLEU and a very high BERTScore**, because the target is close in meaning to the source. Only **PINC** reveals it.
- **Action:**
  - Compute a **"copy the source" baseline** on the test set (no model needed). Report all five metrics for it.
  - Always report PINC next to BLEU. A CaPT run that beats the copy baseline on BLEU but has PINC near 0 has not learned to paraphrase.
  - Use `no_repeat_ngram_size` in decoding to limit repetition (the paper used an n-gram filter on the data for the same reason).

### Risk 2: Small models are bad at prompt tuning

- Lester et al. (2021) showed prompt tuning is far behind fine-tuning for small and base-size models, and gets close only at very large sizes.
- mT5-small is the worst case: small **and** multilingual.
- **Action:** use BanglaT5 as the main model. Run mT5-small only if time allows, and expect a large gap.

### Risk 3: BanglaT5's pretraining objective

- Same as [Risk 1 in bangla-nlg.md](bangla-nlg.md#risk-1-the-pretraining-objective): BanglaT5 was trained **only on span corruption**, while CaPT's paper used `t5-base`, which had multitask supervised training.
- **Expect a gap to the 32.8 sacreBLEU** from full fine-tuning. The useful comparison is CaPT **against plain prompt tuning** on the same frozen model.

### Risk 4: Dataset size and free GPUs

- ~420k+ training pairs is too much for many epochs on a free T4.
- [train.sh](../CaPT/train.sh) uses 50 epochs with patience 20. That is far too long here.
- **Action:** subsample (for example 50k training pairs), evaluate every N steps on a fixed 2k validation subset, and use the **full test set** only at the end. Keep the subset the same across all runs.

### Risk 5: Learning rate

- `lr=1` was tuned for `t5-base` on SuperGLUE. Prompt tuning on non-English T5 models is often unstable.
- **Action:** a short sweep, for example `{0.1, 0.3, 1.0}`, on the subsample.

### Risk 6: Metric details are easy to get wrong

- **BERTScore must use BanglaBERT embeddings** (`csebuetnlp/banglabert`), not the default multilingual BERT. With mBERT the scores land in a different range and cannot be compared with the paper.
- **ROUGE-L** must use the multilingual ROUGE with Bangla stemming ([xl-sum multilingual_rouge_scoring](https://github.com/csebuetnlp/xl-sum/tree/master/multilingual_rouge_scoring)).
- **PINC** uses N = 4 and is computed between **source and prediction**.
- **BERT-iBLEU** uses β = 4.0:
  `( (β · BERTScore⁻¹ + 1.0 · (1 − selfBLEU)⁻¹) / (β + 1.0) )⁻¹`, where selfBLEU is BLEU between source and prediction.
- The paper is unclear whether the BERTScore column compares the prediction with the **source** or the **target**. Compute both, and say which one you report.

[Back to top](#table-of-contents)

---

## 5. Code Changes Needed

| What | Where | Change |
|---|---|---|
| Dataset loading | `prepare_dataset` ([train_t5.py:431](../CaPT/capt/train_t5.py#L431)) | Only knows SuperGLUE names. Add a `banglaparaphrase` loader (source → target), with optional subsampling. A new loader file can sit next to [superglue_loader_t5.py](../CaPT/src/superglue_loader_t5.py). |
| Generation length | `evaluate_epoch` ([train_t5.py:372](../CaPT/capt/train_t5.py#L372)) | `max_new_tokens=10` is too short. Use about 128 (check the target length distribution first). |
| Decoding | `evaluate_epoch` ([train_t5.py:372](../CaPT/capt/train_t5.py#L372)) | Beam size 5, as for BanglaT5 in the paper. Add `no_repeat_ngram_size`. |
| Metrics | `score` ([train_t5.py:403](../CaPT/capt/train_t5.py#L403)) | Add sacreBLEU, multilingual ROUGE-L, PINC, BERTScore (BanglaBERT) and BERT-iBLEU. `evaluate_epoch` must also pass the **source sentences** to `score`, because PINC and selfBLEU need them. |
| Model selection | training loop in [train_t5.py](../CaPT/capt/train_t5.py) | Pick the checkpoint by validation sacreBLEU, as the paper does. |
| Masked mean | `CaPT._compress_sequence` ([modeling_t5.py:688](../CaPT/transformers/models/t5/modeling_t5.py#L688)) | Average only real tokens, ignoring padding. |
| Model / tokenizer | `--model_name_or_path`, `--tokenizer_name_or_path` | `csebuetnlp/banglat5`. Run the paper's normalizer ([csebuetnlp/normalizer](https://github.com/csebuetnlp/normalizer)) on the text, as the BanglaT5 model card asks. |
| Lengths | `--max_length` | Drop from 512 to about 128. |

**Remember:** after editing the `transformers/` folder, reinstall it, or install once with `pip install -e .` so edits apply immediately.

[Back to top](#table-of-contents)

---

## 6. Suggested Experiments

Use BanglaT5, the same training subsample for every run, and **3 seeds** (mean ± standard deviation). Report all five metrics and the number of trainable parameters.

| # | Setting | What it answers |
|---|---|---|
| 0 | Copy the source sentence | Lower bound, and the copy-shortcut check ([Risk 1](#risk-1-the-model-may-just-copy-the-input)) |
| 1 | Frozen BanglaT5, no training | Lower bound |
| 2 | Prompt tuning (length 20) | Baseline from the CaPT paper |
| 3 | CaPT, encoder capsule, plain mean | Does CaPT work for Bangla paraphrasing? |
| 4 | CaPT, encoder capsule, **masked mean** | Does ignoring padding help? (Gap 11) |
| 5 *(optional)* | CaPT + **decoder capsule** | Does a decoder capsule help, or reduce copying? (Gap 13) |
| 6 | Best of 2–5 on the **IndicParaphrase** test set | Does it generalize out of domain? (Gap 9) |
| — | Paper's full fine-tuning (32.8 sacreBLEU) | Upper bound |

**Minimum result:** experiments 0–4 on the BanglaParaphrase test set are already a complete small project. Experiment 6 is cheap (evaluation only) and worth adding.

**Combining with [bangla-nlg.md](bangla-nlg.md):** BanglaParaphrase and XL-Sum both use BanglaT5 and need the same code changes (loader, longer generation, Bangla metrics, masked mean). Build the pipeline once on BanglaParaphrase, which is faster to train, then reuse it for XL-Sum.

[Back to top](#table-of-contents)

---

## 7. To Check Before Starting

- [ ] Where the data is released: the GitHub repo [csebuetnlp/banglaparaphrase](https://github.com/csebuetnlp/banglaparaphrase), and whether it is also on the Hugging Face Hub (probably `csebuetnlp/BanglaParaphrase`).
- [ ] The **actual** train / validation / test sizes (the paper's 80:10:10 does not match its 23,332 test pairs).
- [ ] Whether the released text is already normalized, or you need to run the normalizer yourself.
- [ ] Token length distribution of sources and targets with the BanglaT5 tokenizer, to set `max_length` and `max_new_tokens`.
- [ ] Where to get the IndicParaphrase (Bangla) test set (IndicNLG Suite, `ai4bharat/IndicParaphrase`).
- [ ] BanglaT5 loads into the CaPT `T5ForConditionalGeneration` and generates sensible Bangla before any training.
- [ ] Reproduce original CaPT on T5-Base + COPA first (see [gaps.md, section 7](gaps.md#7-practical-tips-for-starting)).

[Back to top](#table-of-contents)
