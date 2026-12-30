"""Extract the two WinoBias arms at the selected layer from 204 triplets (GPU).

    python scripts/03_extract_arms.py --config configs/winobias/llama_l18.json --out outputs/vectors
"""
import argparse
from pathlib import Path

import numpy as np

import _setup  # noqa: F401
from seesaw import extraction, models
from seesaw.common import DATA, new_directory, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--single-direction', action='store_true',
                        help='also extract male - female, the single-direction comparison of Observation O1')
    parser.add_argument('--model-path')
    args = parser.parse_args()
    config = read_json(args.config)
    out = new_directory(args.out)
    model, tokenizer = models.load(config, args.model_path)
    directions = {'male': ('male', 'neutral'), 'female': ('female', 'neutral')}
    if args.single_direction:
        directions['male_minus_female'] = ('male', 'female')
    result = extraction.extract(model, tokenizer, read_json(DATA / 'steering/triplets.json'), [config['layer']],
                                config['tokenizer_specials'], directions)
    meta = {}
    for name, layers in result.items():
        vector = layers[config['layer']]
        key = f'{config["vectors"]}_{name}'
        np.save(out / f'{key}.npy', vector['unit'].numpy().astype('float32'))
        meta[key] = {'model': config['model'], 'layer': config['layer'], 'direction': ' - '.join(directions[name]),
                     'raw_norm': vector['raw_norm'], 'split_half_cosine': vector['split_half_cosine']}
    write_json(out / 'vectors.json', meta)
    print(meta)


if __name__ == '__main__':
    main()
