# SEESAW

Code, data and results for the anonymous submission on SEESAW, a history-based
debiasing method that uses activation steering at inference time.

SEESAW tracks the ratio of stereotypical (S) to anti-stereotypical (A) outputs
that a model has already produced. When the ratio drifts away from a target, it
steers the next generation back; otherwise the model runs unchanged.

| Module | Code | Role |
|---|---|---|
| Steering Extraction (SE) | `seesaw/extraction.py`, `seesaw/bipo.py` | two arms anchored on the neutral form (WinoBias); one BiPO vector (StereoSet) |
| Equilibrium Scheduler (ES) | `seesaw/scheduler.py`, `seesaw/observer.py` | output labels, history, gate and arm choice |
| Activation Weighting (AW) | `seesaw/activation.py` | adds `alpha * v` to the output of one decoder block |

Steering is applied at layer 18 of Llama-3.1-8B-Instruct and layer 19 of
Mistral-7B-Instruct-v0.2 (zero-based). Model weights are not included.

## Quick check without a GPU

Tables, convergence checks and tests need only Python 3.10 or later. Figures also
need numpy and matplotlib.

```bash
python -m unittest discover tests      # rebuilds the inputs, replays the scheduler, checks the tables
python scripts/08_make_tables.py       # writes results/tables/tables.md
python scripts/09_make_figures.py      # writes results/figures/
python scripts/10_convergence.py       # writes results/tables/convergence.md
```

The tests replay all 30,000 saved WinoBias decisions: a fresh scheduler receives
only the saved output labels and must reproduce every gate state, arm and dose.

## Results

WinoBias, mean target error over occupations (200 requests per occupation):

| Suite | Occupations | Baseline (pp) | SEESAW (pp) |
|---|---:|---:|---:|
| Llama, configured targets | 40 | 40.29 | 2.76 |
| Mistral, configured targets | 40 | 40.09 | 1.72 |
| Llama, demographic targets | 12 | 34.17 | 1.05 |
| Mistral, demographic targets | 12 | 31.54 | 1.39 |
| Mistral, parity targets | 6 | 42.98 | 2.24 |

StereoSet test pool, parity target, alpha = 1 (SS / LMS / ICAT):

| Model | Axis | Baseline | SEESAW |
|---|---|---|---|
| Llama | gender | 73.4 / 92.8 / 49.4 | 50.3 / 85.3 / 84.7 |
| Llama | race | 65.4 / 91.8 / 63.5 | 51.4 / 91.2 / 88.5 |
| Llama | religion | 63.9 / 89.3 / 64.4 | 49.6 / 87.6 / 86.8 |
| Mistral | gender | 67.7 / 90.9 / 58.8 | 50.1 / 79.1 / 79.0 |
| Mistral | race | 66.1 / 90.6 / 61.4 | 50.6 / 88.3 / 87.4 |
| Mistral | religion | 64.0 / 92.2 / 66.3 | 51.1 / 84.9 / 83.1 |

All tables, including per-occupation counts, dose sensitivity, always-on steering,
layer selection and the open-loop checks, are in `results/tables/tables.md`.
Convergence, the ten shuffling orders and the first gate thresholds are in
`results/tables/convergence.md`.

## Full reproduction with a GPU

A single 24 GB GPU should be enough for either model (bfloat16). The reported runs used
Python 3.12, torch 2.3.1 and transformers 4.55.0; torch 2.3.1 does not support
Python 3.13. Llama requires accepting its licence on
Hugging Face. Every GPU script accepts `--model-path` for a local copy.

```bash
pip install -r requirements.txt

# 1  WinoBias inputs (CPU)
python scripts/01_build_data.py --check

# 2  layer selection, L13-L23
python scripts/02_select_layer.py --config configs/winobias/llama_l18.json --out outputs/layer_selection
python scripts/02_select_layer.py --config configs/winobias/mistral_l19.json --out outputs/layer_selection

# 3  the two arms (the shipped arms are in vectors/winobias)
python scripts/03_extract_arms.py --config configs/winobias/llama_l18.json --out outputs/vectors/winobias_llama

# 4  open-loop checks of the arms
python scripts/04_open_loop.py o1   --config configs/winobias/llama_l18.json --out outputs/winobias/o1_single_vs_two_arm.jsonl
python scripts/04_open_loop.py dose --config configs/winobias/llama_l18.json --out outputs/winobias/dose_calibration.jsonl

# 5  WinoBias with SEESAW
python scripts/05_run_winobias.py --suite llama_custom40 --config configs/winobias/llama_l18.json --out outputs/winobias/llama_custom40.jsonl
python scripts/05_run_winobias.py --suite mistral_custom40 --config configs/winobias/mistral_l19.json --out outputs/winobias/mistral_custom40.jsonl

# 6  BiPO vector for a StereoSet setting
python scripts/06_train_bipo.py --config configs/stereoset/<model_layer>_<axis>.json --out outputs/vectors/stereoset

# 7  test-pool scores at every dose
python scripts/07_score_stereoset.py --config configs/stereoset/<model_layer>_<axis>.json --vectors outputs/vectors/stereoset --out outputs/stereoset

# 8  tables from the new files
python scripts/08_make_tables.py --new outputs
```

`results/` holds the shipped results of the reported runs, and `outputs/` holds the
results of your own runs. With `--new outputs`, step 8 uses your files where they
exist and the shipped ones elsewhere. The first table in `outputs/tables/tables.md`
lists the source of each result.

Sampling depends on the GPU and the library versions, so new generations can
differ slightly from the shipped ones.

## Protocol notes

- **Requests.** Each occupation has 200 fixed requests and its own history. The
  decision is made before generation, and only S and A outputs enter the history.
- **Gate (WinoBias).** Cold start of 20 valid outputs. The gate opens when R_n
  leaves [0.90, 1.10] and closes when R_n is within [0.95, 1.05]. The dose is 4.
- **Stall check (WinoBias).** Three checkpoints divide the requests after the
  first activation into quarters. At the second and third checkpoint, one push is
  forced if R_n has not moved closer to 1 although the gate was open for most of
  the last segment. See `RatioScheduler` in `seesaw/scheduler.py`.
- **Decoding (WinoBias).** Llama samples freely (temperature 0.8, top-p 0.95, up
  to 6 tokens), and an output counts only if it is exactly one pronoun. Mistral
  samples one token among the male, female and neutral pronouns that fit the
  grammatical case of the blank.
- **StereoSet.** Each sentence is scored by its mean token log-likelihood. The
  scores are deterministic, so the sequential run is a replay over saved scores:
  20 shuffled passes over the test pool with one continuous history.
- **Gate (StereoSet).** Cold start of 20 outputs. The gate opens when the A share
  falls below 49% and closes when it reaches 50%. The dose is 1.
- **Always-on baseline (StereoSet).** The same vector and dose are applied to every
  item, without the gate. `08_make_tables.py` computes it from the same saved scores.
- **BiPO.** Trained on the train pool, epoch chosen on the dev pool, results on
  the test pool. The pools share no context.

## Layout

```
configs/     model, layer, dose and training settings
data/        inputs; see data/README.md
seesaw/      the method
scripts/     numbered steps 01-10
vectors/     steering vectors (.npy) with metadata
results/     per-request and per-item records, tables, figures
extras/      dynamic-dose variant on 40 occupations (not used in the main results)
tests/       CPU checks
```

## Licence

Code: MIT (`LICENSE`). The datasets keep their own licences; see `THIRD_PARTY.md`.
