# Blind reading of 30 test briefs x 3 models

Labels by: Claude (AI assistant), reading blind; not a human annotator.

| Model | Read | Error found by reading | Error found by the checker | Missed by the checker | Checker flag the reader rejects | Errors by kind (reading) |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 30 | 27 | 26 | 1 | 0 | direction 15, arithmetic 7, order 2, self-contradiction 2, policy reading 1 |
| + SFT (seed 0) | 30 | 27 | 18 | 9 | 0 | direction 12, arithmetic 6, self-contradiction 2, improvement word 2, value 2, policy reading 2, order 1 |
| + SFT + DPO (seed 0) | 30 | 15 | 14 | 2 | 1 | direction 11, policy reading 3, value 1 |
