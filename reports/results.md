# Frozen test set

## Qwen2.5-1.5B-Instruct (162 briefs, 3 training seeds)

| Model | Contradicts the data | Any checker finding | Faithful and useful | Useful, errors aside | Source figures reported | Words |
| --- | --- | --- | --- | --- | --- | --- |
| Base, repetition penalty 1.1 | 70.4% [62%, 78%] | 77.8% [67%, 88%] | 12.3% [4%, 21%] | 59.9% [45%, 75%] | 72.5% [65%, 80%] | 68 |
| Base | 85.8% [77%, 93%] | 91.4% [85%, 97%] | 6.8% [2%, 12%] | 72.8% [63%, 82%] | 87.1% [81%, 92%] | 62 |
| + SFT | 46.9% [38%, 56%] | 60.3% [50%, 70%] | 38.5% [29%, 49%] | 92.0% [86%, 97%] | 96.7% [95%, 98%] | 64 |
| + SFT + DPO | 28.8% [20%, 39%] | 36.2% [27%, 46%] | 52.7% [43%, 61%] | 83.3% [76%, 89%] | 90.4% [84%, 95%] | 65 |

Differences in percentage points:

| | Contradicts the data | Any checker finding | Faithful and useful | Useful, errors aside | Source figures reported |
| --- | --- | --- | --- | --- | --- |
| + SFT vs Base | -38.9 [-50, -27] | -31.1 [-40, -23] | +31.7 [+23, +41] | +19.1 [+10, +28] | +9.6 [+4, +16] |
| + SFT + DPO vs + SFT | -18.1 [-28, -9] | -24.1 [-34, -13] | +14.2 [+3, +25] | -8.6 [-17, -2] | -6.3 [-12, -2] |
| + SFT + DPO vs Base | -57.0 [-66, -46] | -55.1 [-65, -44] | +45.9 [+35, +55] | +10.5 [-1, +22] | +3.2 [-4, +11] |
| + SFT + DPO vs Base, repetition penalty 1.1 | -41.6 [-53, -30] | -41.6 [-53, -30] | +40.3 [+29, +51] | +23.5 [+7, +39] | +17.8 [+8, +27] |

What the checker does not look for (never part of the training signal):

| Model | From/to in the wrong order | Calls a fall an improvement | Invents a cause | Says how large the change was |
| --- | --- | --- | --- | --- |
| Base, repetition penalty 1.1 | 3.1% [0%, 8%] | 5.6% [2%, 11%] | 18.5% [12%, 26%] | 54.9% [45%, 66%] |
| Base | 6.2% [0%, 14%] | 4.9% [2%, 9%] | 19.8% [8%, 33%] | 43.2% [32%, 53%] |
| + SFT | 1.2% [0%, 3%] | 7.2% [2%, 14%] | 3.3% [0%, 8%] | 16.0% [5%, 28%] |
| + SFT + DPO | 0.0% [0%, 0%] | 5.8% [2%, 11%] | 2.1% [0%, 5%] | 0.0% [0%, 0%] |

Contradicted commentaries by company or series:

| | Briefs | Base, repetition penalty 1.1 | Base | + SFT | + SFT + DPO |
| --- | --- | --- | --- | --- | --- |
| Alphabet | 12 | 92% | 83% | 39% | 3% |
| JPMorgan Chase | 18 | 72% | 83% | 24% | 9% |
| Tesla | 16 | 81% | 88% | 46% | 46% |
| US inflation | 40 | 65% | 88% | 68% | 46% |
| US rates | 40 | 62% | 72% | 62% | 32% |
| Visa | 18 | 61% | 100% | 19% | 15% |
| Walmart | 18 | 83% | 100% | 26% | 20% |

Contradictions per 100 commentaries, by type:

| Type | Base, repetition penalty 1.1 | Base | + SFT | + SFT + DPO |
| --- | --- | --- | --- | --- |
| direction | 67.9 | 92.6 | 61.7 | 29.4 |
| arithmetic | 32.7 | 56.2 | 4.1 | 0.0 |
| value | 9.9 | 49.4 | 0.6 | 0.4 |
| period | 5.6 | 9.3 | 4.9 | 1.6 |
| metric | 9.9 | 8.0 | 3.1 | 2.1 |
| scale | 0.0 | 1.2 | 0.0 | 0.0 |
| rounding | 1.2 | 0.0 | 0.0 | 0.8 |
