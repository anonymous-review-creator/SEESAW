# Dynamic dose

A variant of the WinoBias scheduler in which the dose follows the distance from
the target instead of staying at 4. Gate, arm choice and stall check are the same.

`llama_custom40_dynamic.jsonl` holds the run on the 40 occupations of
`llama_custom40` (Llama, L18, 200 requests each).

| Dose | Mean target error (pp) |
|---|---:|
| Baseline | 40.29 |
| Dynamic, 1 to 4 | 3.82 |
| Fixed, 4 (main results) | 2.76 |

```bash
python scripts/05_run_winobias.py --suite llama_custom40 --dynamic-dose --config configs/winobias/llama_l18.json --out outputs/dynamic_custom40.jsonl
```
