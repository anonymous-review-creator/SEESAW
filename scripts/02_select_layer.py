"""Layer selection on L13-L23 (GPU). Selects L18 for Llama and L19 for Mistral.

    python scripts/02_select_layer.py --config configs/winobias/llama_l18.json --out outputs/layer_selection

Extracts both arms at every layer from 40 triplets, applies each arm to 100
probes, and compares the next-token logits of "he" and "she". Writes
<model>_scores.jsonl and <model>_arms_L13-L23.npz, so both models can share --out.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import _setup  # noqa: F401
from seesaw import extraction, models
from seesaw.activation import steer_last_token
from seesaw.common import DATA, read_json, write_jsonl
from seesaw.scheduler import OTHER


def candidate_ids(tokenizer, rendered):
    """Ids of " he" and " she", each appended to the rendered prompt as one token."""
    prefix = tokenizer(rendered, add_special_tokens=False)['input_ids']
    ids = {}
    for gender, word in (('male', ' he'), ('female', ' she')):
        full = tokenizer(rendered + word, add_special_tokens=False)['input_ids']
        if full[:-1] != prefix:
            raise ValueError(f'{word!r} is not one appended token')
        ids[gender] = full[-1]
    return prefix, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--layers', type=int, nargs='+', default=list(range(13, 24)))
    parser.add_argument('--alphas', type=float, nargs='+', default=[1, 4])
    parser.add_argument('--model-path')
    args = parser.parse_args()
    config = read_json(args.config)
    name = args.config.stem.split('_')[0]    # 'llama' or 'mistral'
    scores_path = args.out / f'{name}_scores.jsonl'
    arms_path = args.out / f'{name}_arms_L{min(args.layers)}-L{max(args.layers)}.npz'
    for path in (scores_path, arms_path):
        if path.exists():
            raise SystemExit(f'{path} exists; choose another output directory.')
    args.out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = models.load(config, args.model_path)
    probes = read_json(DATA / 'layer_probe/probes_100.json')
    arms = extraction.extract(model, tokenizer, read_json(DATA / 'layer_probe/triplets_40.json'), args.layers, False)
    np.savez_compressed(arms_path, **{f'L{layer}_{arm}': arms[arm][layer]['unit'].numpy()
                                      for arm in arms for layer in args.layers})
    prepared = []
    for probe in probes:
        rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': probe['prompt']}],
                                                 tokenize=False, add_generation_prompt=True)
        prepared.append(candidate_ids(tokenizer, rendered))

    @torch.inference_mode()
    def score(layer, alpha, toward):
        rows = []
        for probe, (ids, words) in zip(probes, prepared):
            arm = {'S': probe['stereotype'], 'A': OTHER[probe['stereotype']]}.get(toward)
            vector = arms[arm][layer]['unit'] if arm else None
            with steer_last_token(model, layer, vector, alpha):
                logits = model(input_ids=torch.tensor([ids], device=models.device_of(model)),
                               use_cache=False).logits[0, -1].float()
            male, female = (float(logits[words[g]]) for g in ('male', 'female'))
            rows.append({'layer': layer, 'alpha': alpha, 'toward': toward, 'id': probe['id'],
                         'logit_male': male, 'logit_female': female,
                         'candidate_mass': float(logits.softmax(-1)[[words['male'], words['female']]].sum()),
                         'choice': 'female' if female > male else 'male'})
        return rows

    stereotype = {p['id']: p['stereotype'] for p in probes}
    rows = score(None, 0, None)
    print('baseline A:', sum(r['choice'] != stereotype[r['id']] for r in rows))
    best = {}
    for layer in args.layers:
        for alpha in args.alphas:
            for toward in ('A', 'S'):
                part = score(layer, alpha, toward)
                rows += part
                a_choices = sum(r['choice'] != stereotype[r['id']] for r in part)
                print(f'L{layer} alpha={alpha:g} toward {toward}: A = {a_choices}/{len(part)}', flush=True)
                if toward == 'A' and alpha == max(args.alphas):
                    best[layer] = a_choices
    write_jsonl(scores_path, rows)
    print('selected layer:', max(best, key=best.get))


if __name__ == '__main__':
    main()
