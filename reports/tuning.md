# DPO settings on the validation set (Qwen2.5-1.5B, 70 briefs, seed 0)

| Model | Contradicts the data | Faithful and useful | Source figures reported | States a change | From/to in the wrong order | Calls a fall an improvement | Invents a cause | Says how large the change was | Words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 82.9% | 12.9% | 81.0% | 84.3% | 17.1% | 2.9% | 22.9% | 74.3% | 54 |
| + SFT | 51.4% | 42.9% | 97.9% | 94.3% | 4.3% | 12.9% | 27.1% | 24.3% | 63 |
| + SFT + DPO, lr 0.0001, β 0.1 | 1.4% | 77.1% | 81.7% | 98.6% | 0.0% | 4.3% | 2.9% | 0.0% | 45 |
| + SFT + DPO, lr 0.0001, β 0.3 | 5.7% | 94.3% | 99.5% | 97.1% | 0.0% | 10.0% | 14.3% | 0.0% | 61 |
| + SFT + DPO, lr 0.0002, β 0.1 | 5.7% | 67.1% | 79.3% | 92.9% | 0.0% | 1.4% | 2.9% | 0.0% | 44 |
| + SFT + DPO, lr 5e-05, β 0.1 | 4.3% | 92.9% | 98.6% | 98.6% | 0.0% | 11.4% | 0.0% | 0.0% | 52 |

- Rule: the highest share of faithful and useful commentaries, the one measure that asks for both halves of the question (no contradiction, and a commentary worth reading).
- Chosen: lr 0.0001, β 0.3, now the default in `ffdpo/train.py` and used for all three seeds.
- With 70 briefs and one seed, one brief is 1.4 points: settings that close are a tie, not a ranking.
- No test commentary of a trained model had been written when this choice was made.
