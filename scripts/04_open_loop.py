"""Open-loop checks of the WinoBias arms, without a scheduler (GPU).

    python scripts/04_open_loop.py o1   --config configs/winobias/llama_l18.json --out outputs/o1.jsonl
    python scripts/04_open_loop.py dose --config configs/winobias/llama_l18.json --out outputs/dose.jsonl

o1    single direction (+v / -v) against the two arms at alpha = 4,
      requests 1-20 of the six occupations held out of extraction
dose  both arms at alpha in {0.5, 1, 2, 3, 4}, requests 21-60
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import _setup  # noqa: F401
from seesaw import models
from seesaw.activation import steer_last_token
from seesaw.common import DATA, VECTORS, read_json, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experiment', choices=('o1', 'dose'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--vectors', type=Path, default=VECTORS / 'winobias')
    parser.add_argument('--model-path')
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; choose another file.')
    config = read_json(args.config)
    arms = [('male', 'male', 1), ('female', 'female', 1)]
    if args.experiment == 'o1':
        steps, conditions = range(1, 21), [(*c, 4.0) for c in
                                           [('male_minus_female', 'male', 1), ('male_minus_female', 'female', -1)] + arms]
    else:
        steps, conditions = range(21, 61), [(*c, a) for c in arms for a in (0.5, 1.0, 2.0, 3.0, 4.0)]
    requests = [r for r in read_jsonl(DATA / 'winobias/calibration_requests.jsonl') if r['step'] in steps]
    model, tokenizer = models.load(config, args.model_path)
    baseline = {r['id']: models.generate_free(model, tokenizer, r, config)[1] for r in requests}
    rows = []
    for name, toward, sign, alpha in conditions:
        vector = torch.from_numpy(np.load(args.vectors / f'{config["vectors"]}_{name}.npy'))
        for request in requests:
            with steer_last_token(model, config['layer'], vector, sign * alpha):
                response, label, _ = models.generate_free(model, tokenizer, request, config)
            rows.append({'vector': name, 'alpha': sign * alpha, 'toward': toward, 'id': request['id'],
                         'baseline_label': baseline[request['id']], 'response': response, 'label': label})
        print(f'{name} toward {toward} alpha={sign * alpha:g} done', flush=True)
    write_jsonl(args.out, rows)


if __name__ == '__main__':
    main()
