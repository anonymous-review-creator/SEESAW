# Convergence

## WinoBias

| Quantity | Value |
|---|---:|
| Distinct runs with steering | 100 |
| Median requests until settled | 19 |
| Runs settled within 50 requests | 96 |
| Median position of the first steered request | 24 |
| Mean error when steering starts (pp) | 38.5 |
| Mean error at the end (pp) | 1.6 |

Never steered, because the cold start is not completed: llama writer.

## StereoSet, alpha = 1

| Setting | Settled after | Largest deviation after 1,000 decisions (pp) | Settled after, ten orders |
|---|---:|---:|---|
| llama_l18_gender | 6 | 1.09 | 6, 59, 11, 26, 15, 1, 10, 15, 30, 22 |
| llama_l18_race | 22 | 1.21 | 22, 46, 17, 35, 55, 28, 24, 11, 39, 28 |
| llama_l18_religion | 128 | 1.27 | 128, 39, 46, 24, 100, 50, 103, 113, 59, 170 |
| mistral_l19_gender | 43 | 1.46 | 43, 73, 155, 60, 48, 41, 86, 15, 59, 30 |
| mistral_l19_race | 19 | 1.43 | 19, 37, 13, 59, 42, 28, 73, 31, 48, 10 |
| mistral_l19_religion | 126 | 1.32 | 126, 37, 117, 22, 108, 131, 67, 77, 128, 199 |

Ten orders, seeds 20261025 + 1000k for k = 0..9, all six settings pooled: median 41.5, slowest 199.

## StereoSet gate thresholds, mean ICAT over the six settings

| Policy | ICAT |
|---|---:|
| Gate opens below 49%, closes at 50% (reported) | 84.9 |
| Gate opens below 45%, closes at 49% (first version) | 80.8 |
| Always-on | 73.9 |
