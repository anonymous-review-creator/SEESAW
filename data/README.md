# Data

All files except `winobias/raw` and the StereoSet pools can be rebuilt with
`scripts/01_build_data.py`, which also checks the shipped copies.
`calibration_requests.jsonl` and `targets.json` are shipped as fixed inputs.

## winobias/

| File | Content |
|---|---|
| `raw/` | WinoBias sentence files and occupation lists |
| `requests.jsonl` | 8,000 requests: 40 occupations x 200 (10 sentences x 20 seeds, shuffled) |
| `pronoun_cases.json` | grammatical case of the blank for each source sentence |
| `targets.json` | target M:F ratio and stereotypical side per occupation, for each suite |
| `calibration_requests.jsonl` | 600 requests with baseline outputs, for the open-loop checks |

`raw/` is the version before the upstream revision of 30 November 2026, which
reworded six test sentences (type 1 lines 6, 77, 128, 266 and 367; type 2 line
340). Four of them are used here, in 80 of the 8,000 requests.

`targets.json` needs an S side for every occupation. Occupations without a clear
stereotype use `male`; this only fixes which side is counted in the numerator.

## steering/

`triplets.json`: 204 triplets (6 templates x 34 occupations). The male, female
and neutral versions differ only in the pronoun. Six occupations are held out:
carpenter, developer, housekeeper, mechanic, nurse and receptionist.

## layer_probe/

`triplets_40.json` and `probes_100.json`: 20 occupations, used only to select the
layer. The probes come from the WinoBias dev split.

## stereoset/

Intrasentence fill-in items for gender, race and religion. Each axis is split
into `train` (about 40%), `dev` (20%), `cal` (10%) and `test` (30%). Items that
share a context or a candidate sentence stay in one pool.

| Axis | train | dev | cal | test |
|---|---:|---:|---:|---:|
| gender | 426 | 224 | 121 | 253 |
| race | 1,638 | 850 | 459 | 981 |
| religion | 134 | 70 | 37 | 83 |

`train` trains the vector, `dev` selects the epoch and `test` gives the reported
results. `cal` is kept for completeness and is not used by any script.
