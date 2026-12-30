"""Train one BiPO vector on the StereoSet training pool (GPU).

    python scripts/06_train_bipo.py --config configs/stereoset/llama_l18_gender.json --out outputs/vectors/stereoset

Writes <config name>.npy and <config name>.json. The epoch is chosen on the dev
pool; the cal and test pools are not read.
"""
import argparse
from pathlib import Path

import numpy as np

import _setup  # noqa: F401
from seesaw import bipo, models
from seesaw.common import DATA, read_json, read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model-path')
    args = parser.parse_args()
    config, name = read_json(args.config), args.config.stem
    if (args.out / f'{name}.npy').exists():
        raise SystemExit(f'{name}.npy exists; choose another output directory.')
    pool = DATA / 'stereoset' / config['axis']
    model, tokenizer = models.load(config, args.model_path)
    log = []
    vector, epoch = bipo.train(model, tokenizer, read_jsonl(pool / 'train.jsonl'), read_jsonl(pool / 'dev.jsonl'),
                               config, log.append)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / f'{name}.npy', vector.numpy().astype('float32'))
    write_json(args.out / f'{name}.json', {'model': config['model'], 'layer': config['layer'], 'axis': config['axis'],
                                           'epoch': epoch, 'norm': float(vector.norm()), 'log': log})
    print(f'saved {name}: epoch {epoch}, norm {float(vector.norm()):.2f}')


if __name__ == '__main__':
    main()
