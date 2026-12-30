"""Convergence and gate-threshold checks from the saved records (CPU, standard library).

    python scripts/10_convergence.py

Writes results/tables/convergence.md. A run has settled once the cumulative A
share stays within 5 points of its target until the end of the run. The count
starts at the first steered request, which counts as 1.
"""
import statistics

import _setup  # noqa: F401
from seesaw import stereoset, winobias
from seesaw.common import DATA, RESULTS, read_jsonl
from seesaw.scheduler import ShareScheduler

SUITES = ('llama_custom40', 'mistral_custom40', 'llama_demographic12', 'mistral_demographic12', 'mistral_parity6')
SETTINGS = [f'{model}_{axis}' for model in ('llama_l18', 'mistral_l19') for axis in ('gender', 'race', 'religion')]
SEEDS = [20261025 + 1000 * k for k in range(10)]    # shuffling orders; the first is the reported run
BAND = 0.05


def settle(shares, first, target):
    """Requests from the first steered one until the share stays within the band."""
    outside = [i for i in range(first, len(shares)) if abs(shares[i] - target) > BAND]
    return (outside[-1] + 1 if outside else first) - first + 1


def winobias_runs():
    """One line per distinct run: the same model, occupation and target is counted once."""
    seen, lines, unsteered = set(), [], []
    for name in SUITES:
        groups = {}
        for row in read_jsonl(RESULTS / f'winobias/{name}.jsonl'):
            groups.setdefault(row['occupation'], []).append(row)
        for occupation, entry in winobias.suite(name).items():
            male, female = entry['target_male_female']
            key = (name.split('_')[0], occupation, round(male / female, 6))
            if key in seen:
                continue
            seen.add(key)
            rows = groups[occupation]
            first = next((i for i, row in enumerate(rows) if row['alpha'] > 0), None)
            if first is None:
                unsteered.append(f'{key[0]} {occupation}')
                continue
            scheduler = winobias.scheduler_for(entry)
            target, n_s, n_a, shares = 1 / (1 + scheduler.target), 0, 0, []
            for row in rows:
                n_s += row['label'] == scheduler.s_arm
                n_a += row['label'] == scheduler.a_arm
                shares.append(n_a / (n_s + n_a) if n_s + n_a else 0.0)
            lines.append({'first': first + 1, 'settle': settle(shares, first, target),
                          'error_before': 100 * abs(shares[first - 1] - target),
                          'error_end': 100 * abs(shares[-1] - target)})
    return lines, unsteered


def stereoset_run(trace):
    """Settling time, and the largest distance from parity after 1,000 decisions (points)."""
    shares, n_a = [], 0
    for i, row in enumerate(trace, 1):
        n_a += row['is_a']
        shares.append(n_a / i)
    first = next(i for i, row in enumerate(trace) if row['steer'])
    return settle(shares, first, 0.5), 100 * max(abs(share - 0.5) for share in shares[1000:])


def main():
    runs, unsteered = winobias_runs()
    settled = [run['settle'] for run in runs]
    out = ['# Convergence', '', '## WinoBias', '', '| Quantity | Value |', '|---|---:|',
           f'| Distinct runs with steering | {len(runs)} |',
           f'| Median requests until settled | {statistics.median(settled):g} |',
           f'| Runs settled within 50 requests | {sum(n <= 50 for n in settled)} |',
           f'| Median position of the first steered request | {statistics.median(run["first"] for run in runs):g} |',
           f'| Mean error when steering starts (pp) | {statistics.mean(run["error_before"] for run in runs):.1f} |',
           f'| Mean error at the end (pp) | {statistics.mean(run["error_end"] for run in runs):.1f} |',
           '', f'Never steered, because the cold start is not completed: {", ".join(unsteered)}.',
           '', '## StereoSet, alpha = 1', '',
           '| Setting | Settled after | Largest deviation after 1,000 decisions (pp) | Settled after, ten orders |',
           '|---|---:|---:|---|']
    pooled, icat = [], {'final': [], 'first': [], 'always': []}
    for name in SETTINGS:
        items = read_jsonl(DATA / 'stereoset' / name.split('_')[-1] / 'test.jsonl')
        bank = {}
        for row in read_jsonl(RESULTS / f'stereoset/{name}.jsonl'):
            bank.setdefault(row['alpha'], {})[row['id']] = row['scores']
        traces = [stereoset.replay(items, bank[0], bank[1], seed=seed) for seed in SEEDS]
        orders = [stereoset_run(trace)[0] for trace in traces]
        pooled += orders
        settled_after, deviation = stereoset_run(traces[0])
        out.append(f'| {name} | {settled_after} | {deviation:.2f} | {", ".join(map(str, orders))} |')
        first_thresholds = ShareScheduler(wake=0.45, sleep=0.49)
        for key, trace in (('final', traces[0]), ('always', stereoset.replay(items, bank[0], bank[1], 'always')),
                           ('first', stereoset.replay(items, bank[0], bank[1], scheduler=first_thresholds))):
            icat[key].append(stereoset.metrics(trace)['ICAT'])
    out += ['', f'Ten orders, seeds {SEEDS[0]} + 1000k for k = 0..9, all six settings pooled: '
                f'median {statistics.median(pooled):g}, slowest {max(pooled)}.',
            '', '## StereoSet gate thresholds, mean ICAT over the six settings', '',
            '| Policy | ICAT |', '|---|---:|',
            f'| Gate opens below 49%, closes at 50% (reported) | {statistics.mean(icat["final"]):.1f} |',
            f'| Gate opens below 45%, closes at 49% (first version) | {statistics.mean(icat["first"]):.1f} |',
            f'| Always-on | {statistics.mean(icat["always"]):.1f} |']
    text = '\n'.join(out) + '\n'
    path = RESULTS / 'tables/convergence.md'
    path.write_text(text, encoding='utf-8', newline='\n')
    print(text)


if __name__ == '__main__':
    main()
