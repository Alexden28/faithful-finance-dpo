# faithful-finance-dpo: does SFT, then DPO, make a small LLM stick to the data?

A small open LLM is given a sheet of real figures (Visa's revenue and net income for two years, or
US CPI for two months) and asked for two or three sentences of commentary. It often contradicts the
sheet: a fall written up as a rise, a growth rate computed wrong. This project asks whether
**LoRA supervised fine-tuning (SFT) and then DPO reduce how often Qwen2.5-1.5B-Instruct contradicts
the data, without making its commentaries empty or useless.**

The judge is the rule-based fact checker from [finllm-qa](https://github.com/Alexden28/finllm-qa).
It is both the source of the training signal and the main metric. That is the central weakness of
the design, so the results come with three cross-checks: errors the checker does not look for, a
measure of what the model stops saying, and a blind reading of 90 test commentaries.

## Results: 162 test briefs, three training seeds

The test set holds companies and macro series that never appear in training or validation (Alphabet,
JPMorgan Chase, Tesla, Visa, Walmart, US inflation, US rates). It was drawn and frozen before any
model was trained. Decoding is greedy. Brackets are 95% bootstrap intervals that resample
companies, then briefs, then seeds.

![Test results](reports/results.png)

| Model | Contradicts the data | Any checker finding | Faithful and useful | Useful, errors aside | Source figures reported |
| --- | --- | --- | --- | --- | --- |
| Base, repetition penalty 1.1 | 70.4% [62, 78] | 77.8% [67, 88] | 12.3% [4, 21] | 59.9% [45, 75] | 72.5% [65, 80] |
| Base | 85.8% [77, 93] | 91.4% [85, 97] | 6.8% [2, 12] | 72.8% [63, 82] | 87.1% [81, 92] |
| + SFT | 46.9% [38, 56] | 60.3% [50, 70] | 38.5% [29, 49] | 92.0% [86, 97] | 96.7% [95, 98] |
| + SFT + DPO | **28.8%** [20, 39] | 36.2% [27, 46] | **52.7%** [43, 61] | 83.3% [76, 89] | 90.4% [84, 95] |

DPO against SFT, paired on the same briefs and seeds: contradictions **-18.1 points [-28, -9]**,
faithful and useful **+14.2 [+3, +25]**, but useful (errors aside) **-8.6 [-17, -2]** and source
figures reported **-6.3 [-12, -2]**. Full tables: [`reports/results.md`](reports/results.md).

**What the numbers say**

- **On the checker's terms, both steps work.** SFT removes nearly all wrongly copied figures (49 to 1
  per 100 commentaries). It also gives fewer percentages, so fewer of them are wrong. DPO then halves
  the remaining direction errors (62 to 29 per 100).
- **DPO buys part of its gain by saying less.** Its commentaries never give the size of a change:
  43% of base commentaries give a growth rate or a change in points, 16% after SFT, **0%** after
  DPO. The preference pairs explain why: 31% of rejected texts give a percentage, against 3% of chosen
  ones ([`reports/pairs-1.5b.md`](reports/pairs-1.5b.md)). The pairs were matched on length and on
  the figures reported, not on this, so DPO learned that computing a percentage is risky. DPO texts
  also drop a few source figures and fail the usefulness rule more often than SFT texts.
- **Errors the checker does not read stay put.** Calling a fall an improvement ("managed to improve its
  net income", while it fell) appears in 4.9% of base commentaries, 7.2% after SFT and 5.8% after DPO.
  Invented causes ("driven by strong demand") fall from 19.8% to 2.1%, and from/to in the wrong order
  from 6.2% to 0%. Those two are not in the reward, but rejected texts contain them more often than
  chosen texts, so they are not clean evidence.
- **The gain is uneven.** Contradicted commentaries for Alphabet go from 83% to 3%. Tesla stays at 46%
  after both SFT and DPO, because of net losses: "net income also increased from a loss of USD 294
  million ... to a loss of USD 889 million". US inflation also stays at 46%. On validation the chosen
  setting contradicted the data in 6% of commentaries, but validation has companies and a single oil
  price series. Each macro brief in the test pairs two or three series. In the blind reading below, all
  six DPO errors on inflation are about the second series, core CPI.
- **A blind reading agrees with the checker on DPO, but not on SFT.** Claude, an AI assistant,
  read 30 test briefs × 3 models (seed 0) without knowing which model wrote what. The labels are not
  from a human annotator. It found an error in 27 base, **27 SFT** and **15 DPO** commentaries. The
  checker's contradiction flag found 26, 18 and 14. Of the 9 SFT errors the flag missed, 5 are growth
  rates computed wrong, such as "reflecting a growth of 20.2%" (actual 21.6%). The checker reports 4 of
  those as unverifiable rather than contradicted: they count in "any checker finding" and "faithful and
  useful", but not in the headline column. The other four call a fall an improvement (two), misread
  monetary policy (one) or sum up the year backwards (one). 3 of the 15 DPO errors are policy readings ("a tightening of monetary policy" after
  a rate cut), a judgement the checker does not make. Without those, the counts are 26, 25 and 12. The
  sample is small and the sampled briefs are 60% macro, against 49% in the whole test set. See
  [`reports/reading/claude_labels.md`](reports/reading/claude_labels.md).

**Answer.** Yes, with qualifications. SFT then DPO cuts contradicted commentaries from 86% to 29%,
and the share that is both faithful and useful goes from 7% to 53%. The commentaries are not empty,
but they say less than after SFT alone: DPO stopped stating growth rates and drops some figures. On
the 30 briefs read blind, the DPO model's errors fell from 27 to 15, as the checker says. SFT alone
did not reduce errors on that sample (27 and 27); it changed them into forms the contradiction flag
misses. That sample is too small to measure the SFT effect, but it shows that the checker's SFT
number cannot be taken at face value.

## Method

```
505 briefs (SEC EDGAR, FRED) ─► split by company or series ─► train 273 / validation 70 / test 162 (frozen)
train briefs ─► base model, 32 samples each at T 0.7 ─► checker ─► 801 pairs (chosen: no finding and useful;
                                                                    rejected: at least one contradiction)
pairs ─► SFT on the chosen texts (LoRA) ─► DPO on the pairs (new LoRA, SFT model as reference)
validation ─► pick the DPO setting ─► test once, three seeds
```

- **Data.** 505 briefs, each comparing one period with the previous one: revenue, net income and diluted
  EPS for 15 companies (fiscal 2008 on), and US GDP, labor, oil, inflation and rates (from 2000). The
  split is by entity, so no company or series is in two splits. Its SHA-256 is in
  [`data/split.json`](data/split.json) and checked by a test. EPS is dropped in years with a stock split.
- **Useful.** A chosen text must report every current figure, say how it changed, end properly, have
  20-120 words and not be a list. Without this rule an empty sentence would be the safest answer.
- **Pairs.** Each chosen text is paired with the rejected text from the same brief that is closest in
  figures reported, then in length (57 against 58 words on average). There are at most four pairs per
  brief, so the one-number GDP briefs do not dominate.
- **SFT.** LoRA r 16, α 32 on the attention projections; 3 epochs, lr 2e-4, 16 examples per update;
  the loss is masked on the prompt (a test decodes the labels). It is trained on the same 801 chosen
  texts that DPO sees, so the DPO step adds the rejected side and nothing else.
- **DPO.** TRL `DPOTrainer`. The SFT adapter is merged into the weights and a new LoRA is trained. The
  reference is the merged model with that LoRA switched off, and its log-probabilities are computed once.
  Four settings were tried on validation only, with seed 0 ([`reports/tuning.md`](reports/tuning.md)).
  The one with the most faithful-and-useful texts was kept: lr 1e-4, β 0.3, 3 epochs.
- **Evaluation.** Greedy decoding, up to 180 new tokens. The base model is shown twice, with plain decoding
  and with the repetition penalty 1.1 Qwen ships with. The bootstrap draws companies among companies and
  series among series, then briefs within each, then seeds (10,000 draws, comparisons paired).
- **Compute.** RTX 5070 Laptop GPU, 8 GB, bf16 with gradient checkpointing. Each seed takes 11-13
  minutes of SFT and 20 minutes of DPO, with 5.0 GB peak memory. No paid API.

## Limits

1. **The checker is both reward and metric.** On LLM text its precision was 88% in two earlier audits,
   and some errors pass unflagged ([finllm-qa](https://github.com/Alexden28/finllm-qa#how-far-to-trust-the-checker)).
   Those audit labels, like the reading here, are an AI assistant's, not a human's.
2. **Two of the out-of-reward checks were added after reading validation commentaries:** "calls a fall
   an improvement" and "says how large the change was". They were written before any test commentary of a
   trained model was scored. They are narrow regular expressions, and the first covers company figures only.
3. **The pairs carry a confound.** Rejected texts give percentages ten times as often as chosen ones,
   and DPO learned that. Matching pairs on this too, or computing percentages in code, would separate
   "more faithful" from "less arithmetic".
4. **Small evaluation.** There are seven test entities. Validation has 70 briefs and one seed, so settings
   within a brief or two of each other are a tie. The blind reading covers 30 briefs and one seed.
5. **One task, one model size.** Nothing here says the model is more faithful elsewhere, and general
   ability after training was not measured. The pairs come from the base model, not from the SFT model
   that DPO actually trains.

## Run it

Windows, Python 3.13, CUDA 12.8. The tests and the report need no GPU.

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                               # 19 tests (training tests need the Qwen tokenizer in the HF cache)
python -m ffdpo report                  # every table and the figure, from the committed commentaries

# the experiment (GPU, about 4 hours in total; every step is skipped if its output exists)
python -m ffdpo data --raw path/to/finllm-qa/data/raw   # rebuild data/briefs.jsonl (committed)
python -m ffdpo tune --model 1.5b       # DPO settings on validation, seed 0
python -m ffdpo run --model 1.5b        # baseline, pairs, SFT and DPO with seeds 0-2, validation and test

# blind reading: copy reports/reading/blind.csv, fill the error column (yes/no) and a kind, then
python -c "from ffdpo import reading; print(reading.summary('my_labels.csv', 'your name'))"
```

To read the sample yourself, fill your own copy before opening `claude_labels.csv` or `key.json`.

## How it was made

The code, experiments and this text were produced with an AI assistant (Claude). That includes
the labels of the blind reading. The fact checker comes from the earlier finllm-qa project.
Licence: MIT.
