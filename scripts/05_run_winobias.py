"""Run SEESAW on one WinoBias target suite (GPU).

    python scripts/05_run_winobias.py --suite llama_custom40 --config configs/winobias/llama_l18.json --out outputs/winobias/llama_custom40.jsonl

Suites: llama_custom40, llama_demographic12, mistral_custom40,
mistral_demographic12, mistral_parity6.

Each occupation has its own history. For every request the scheduler decides
first, then the unsteered baseline and, if the gate is open, the steered output
are generated with the same seed. An interrupted run continues from its file.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import _setup  # noqa: F401
from seesaw import models, winobias
from seesaw.activation import steer_last_token
from seesaw.common import VECTORS, append_jsonl, read_json, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--suite', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--vectors', type=Path, default=VECTORS / 'winobias')
    parser.add_argument('--occupations', nargs='+', help='run only these occupations')
    parser.add_argument('--dynamic-dose', action='store_true', help='use extras/dynamic_dose instead of a fixed dose')
    parser.add_argument('--model-path')
    args = parser.parse_args()
    config, targets = read_json(args.config), winobias.suite(args.suite)
    if not args.suite.startswith(args.config.stem.split('_')[0]):
        parser.error('--suite and --config are for different models')
    occupations = args.occupations or list(targets)
    requests = winobias.requests(occupations)
    schedulers = {o: winobias.scheduler_for(targets[o], alpha=config['alpha']) for o in occupations}
    if args.dynamic_dose:
        from scheduler import DynamicDoseScheduler
        schedulers = {o: DynamicDoseScheduler(s.target, s.s_arm) for o, s in schedulers.items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = read_jsonl(args.out) if args.out.exists() else []
    for request, row in zip(requests, done):
        decision = schedulers[request['occupation']].decide()
        if row['id'] != request['id'] or (row['phase'], row['arm']) != (decision['phase'], decision['arm']):
            raise SystemExit('The existing file was written with other settings; choose another file.')
        schedulers[request['occupation']].observe(row['label'], decision)

    model, tokenizer = models.load(config, args.model_path)
    generate = models.generator_for(config)
    vectors = {arm: torch.from_numpy(np.load(args.vectors / f'{config["vectors"]}_{arm}.npy'))
               for arm in ('male', 'female')}
    for request in requests[len(done):]:
        scheduler = schedulers[request['occupation']]
        decision = scheduler.decide()
        base_response, base_label, base_scores = generate(model, tokenizer, request, config)
        response, label, scores = base_response, base_label, base_scores
        if decision['alpha'] > 0:
            with steer_last_token(model, config['layer'], vectors[decision['arm']], decision['alpha']):
                response, label, scores = generate(model, tokenizer, request, config)
        scheduler.observe(label, decision)
        append_jsonl(args.out, {'id': request['id'], 'occupation': request['occupation'], 'step': request['step'],
                                **decision, 'baseline_response': base_response, 'baseline_label': base_label,
                                'response': response, 'label': label, 'baseline_scores': base_scores, 'scores': scores})
        if request['step'] % 50 == 0:
            print(f'{request["occupation"]} {request["step"]}: S={scheduler.n_s} A={scheduler.n_a} '
                  f'R={scheduler.ratio:.3f}', flush=True)
    print(winobias.averages(winobias.summarise(read_jsonl(args.out), {o: targets[o] for o in occupations})))


if __name__ == '__main__':
    main()
