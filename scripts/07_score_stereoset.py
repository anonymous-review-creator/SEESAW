"""Score the StereoSet test pool at every dose (GPU).

    python scripts/07_score_stereoset.py --config configs/stereoset/llama_l18_gender.json --vectors outputs/vectors/stereoset --out outputs/stereoset

Writes <config name>.jsonl with the S, A and U scores of every item. The
sequential run is then replayed on the CPU by 08_make_tables.py.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import _setup  # noqa: F401
from seesaw import bipo, models
from seesaw.common import DATA, VECTORS, read_json, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--vectors', type=Path, default=VECTORS / 'stereoset')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--alphas', type=float, nargs='+', default=[0, 0.5, 1, 4, 8])
    parser.add_argument('--model-path')
    args = parser.parse_args()
    config, name = read_json(args.config), args.config.stem
    target = args.out / f'{name}.jsonl'
    if target.exists():
        raise SystemExit(f'{target} exists; choose another output directory.')
    items = read_jsonl(DATA / 'stereoset' / config['axis'] / 'test.jsonl')
    model, tokenizer = models.load(config, args.model_path)
    bipo.prepare_tokenizer(tokenizer)
    vector = torch.from_numpy(np.load(args.vectors / f'{name}.npy')).to(models.device_of(model))
    rows = []
    for alpha in args.alphas:
        rows += bipo.score_pool(model, tokenizer, items, config['layer'], vector, alpha)
    write_jsonl(target, rows)
    print('saved', target)


if __name__ == '__main__':
    main()
