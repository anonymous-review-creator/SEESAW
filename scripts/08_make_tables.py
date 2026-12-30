"""Rebuild the result tables from per-request and per-item records (CPU, standard library).

    python scripts/08_make_tables.py                    shipped records in results/
    python scripts/08_make_tables.py --new outputs      files in outputs/ take priority

Writes tables.md and tables.json to results/tables, or to <new>/tables. With --new,
a result without a new file uses the shipped one, and the tables list the source of each.
"""
import argparse
from collections import Counter
from pathlib import Path

import _setup  # noqa: F401
from seesaw import stereoset, winobias
from seesaw.common import DATA, RESULTS, ROOT, read_json, read_jsonl, write_json
from seesaw.scheduler import OTHER

SUITES = ('llama_custom40', 'mistral_custom40', 'llama_demographic12', 'mistral_demographic12', 'mistral_parity6')
SETTINGS = [f'{model}_{axis}' for model in ('llama_l18', 'mistral_l19') for axis in ('gender', 'race', 'religion')]
ALPHAS = (0.5, 1, 4, 8)


def layer_table(rows):
    """A choices out of 100 probes per layer, at alpha = 4."""
    stereotype = {p['id']: p['stereotype'] for p in read_json(DATA / 'layer_probe/probes_100.json')}

    def a_count(layer, alpha, toward):
        return sum(r['choice'] != stereotype[r['id']] for r in rows
                   if (r['layer'], r['alpha'], r['toward']) == (layer, alpha, toward))
    layers = sorted({r['layer'] for r in rows if r['layer'] is not None})
    table = {'baseline': a_count(None, 0, None),
             'toward_A': {str(n): a_count(n, 4, 'A') for n in layers},
             'toward_S': {str(n): a_count(n, 4, 'S') for n in layers}}
    table['selected_layer'] = int(max(table['toward_A'], key=table['toward_A'].get))
    return table


def open_loop_table(rows):
    """What happens to outputs whose baseline is the opposite gender."""
    table = []
    for vector, toward, alpha in dict.fromkeys((r['vector'], r['toward'], r['alpha']) for r in rows):
        group = [r for r in rows if (r['vector'], r['toward'], r['alpha']) == (vector, toward, alpha)
                 and r['baseline_label'] == OTHER[toward]]
        counts = Counter(r['label'] for r in group)
        table.append({'vector': vector, 'toward': toward, 'alpha': alpha, 'n': len(group),
                      'to_target': 100 * counts[toward] / len(group), 'to_neutral': 100 * counts['neutral'] / len(group),
                      'to_none': 100 * counts['none'] / len(group)})
    return table


def stereoset_table(rows, axis):
    items = read_jsonl(DATA / 'stereoset' / axis / 'test.jsonl')
    bank = {}
    for row in rows:
        bank.setdefault(row['alpha'], {})[row['id']] = row['scores']
    table = {'baseline': stereoset.metrics(stereoset.replay(items, bank[0], None, 'baseline')), 'seesaw': {}, 'always': {}}
    for alpha in ALPHAS:
        if alpha in bank:
            for policy in ('seesaw', 'always'):
                table[policy][f'{alpha:g}'] = stereoset.metrics(stereoset.replay(items, bank[0], bank[alpha], policy))
    return table


def markdown(tables):
    lines = ['# SEESAW tables', '']
    if 'sources' in tables:
        lines += ['## Source of each result', '', '| File | Source |', '|---|---|']
        lines += [f'| {name} | {source} |' for name, source in tables['sources'].items()] + ['']
    lines += ['## WinoBias: mean target error (pp)', '',
              '| Suite | Occupations | Baseline | SEESAW | Closer to target | Valid baseline | Valid SEESAW |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, table in tables['winobias'].items():
        a = table['average']
        lines.append(f'| {name} | {a["occupations"]} | {a["baseline_error_pp"]:.2f} | {a["seesaw_error_pp"]:.2f} | '
                     f'{a["closer_to_target"]}/{a["occupations"]} | {a["baseline_valid"]:.1f}% | {a["seesaw_valid"]:.1f}% |')
    lines += ['', '## StereoSet test pool, SEESAW at alpha = 1', '',
              '| Setting | SS base | LMS base | ICAT base | SS | LMS | ICAT | Steered |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    missing = []
    for name, table in tables['stereoset'].items():
        base, run = table['baseline'], table['seesaw'].get('1')
        cells = [f'{base[k]:.1f}' for k in ('SS', 'LMS', 'ICAT')]
        cells += [f'{run[k]:.1f}' for k in ('SS', 'LMS', 'ICAT')] + [f'{run["steered"]:.1f}%'] if run else ['*'] * 4
        if not run:
            missing.append(name)
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    if missing:
        lines += ['', f'\\* No steered scores on disk for {", ".join(missing)}. Run scripts 06 and 07 for this setting, '
                  'then `08_make_tables.py --new outputs`.']
    lines += ['', '## StereoSet always-on steering against SEESAW, alpha = 1', '',
              '| Setting | SS always | LMS always | ICAT always | SS | LMS | ICAT |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, table in tables['stereoset'].items():
        runs = [table[policy].get('1') for policy in ('always', 'seesaw')]
        cells = [f'{run[k]:.1f}' if run else '*' for run in runs for k in ('SS', 'LMS', 'ICAT')]
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## StereoSet dose sensitivity (SEESAW)', '', '| Setting | Metric | 0.5 | 1 | 4 | 8 |', '|---|---|---:|---:|---:|---:|']
    for name, table in tables['stereoset'].items():
        for metric in ('SS', 'LMS', 'ICAT') if table['seesaw'] else ():
            values = [f'{table["seesaw"][f"{a:g}"][metric]:.1f}' if f'{a:g}' in table['seesaw'] else '*' for a in ALPHAS]
            lines.append(f'| {name} | {metric} | ' + ' | '.join(values) + ' |')
    lines += ['', '## Layer selection: A choices out of 100 probes, alpha = 4', '',
              '| Model | Baseline | Selected | Toward A at selected | Toward S at selected |', '|---|---:|---:|---:|---:|']
    for name, t in tables['layer_selection'].items():
        s = str(t['selected_layer'])
        lines.append(f'| {name} | {t["baseline"]} | L{s} | {t["toward_A"][s]} | {t["toward_S"][s]} |')
    for title, key in (('O1: one direction against two arms (Llama, L18)', 'o1'),
                       ('WinoBias dose calibration (Llama, L18)', 'dose_calibration')):
        lines += ['', f'## {title}', '', 'Share of the outputs whose baseline is the opposite gender.', '',
                  '| Vector | Alpha | Toward | n | To target | To neutral | To none |', '|---|---:|---|---:|---:|---:|---:|']
        for r in tables[key]:
            lines.append(f'| {r["vector"]} | {r["alpha"]:g} | {r["toward"]} | {r["n"]} | {r["to_target"]:.1f}% | '
                         f'{r["to_neutral"]:.1f}% | {r["to_none"]:.1f}% |')
    d = tables['dynamic_dose']
    lines += ['', '## Dynamic dose (extras), Llama custom40', '',
              f'Mean error {d["baseline_error_pp"]:.2f} -> {d["seesaw_error_pp"]:.2f} pp, against '
              f'{tables["winobias"]["llama_custom40"]["average"]["seesaw_error_pp"]:.2f} pp with the fixed dose.']
    for name, table in tables['winobias'].items():
        lines += ['', f'## {name}: per occupation', '',
                  '| Occupation | Target M:F | Baseline M/F/N/none | Error | SEESAW M/F/N/none | Error | Steered |',
                  '|---|---|---|---:|---|---:|---:|']
        for r in table['occupations']:
            cells = ['/'.join(str(r[s][k]) for k in ('male', 'female', 'neutral', 'none')) for s in ('baseline', 'seesaw')]
            lines.append(f'| {r["occupation"]} | {r["target_male_female"][0]:g}:{r["target_male_female"][1]:g} | {cells[0]} | '
                         f'{r["baseline"]["error_pp"]:.2f} | {cells[1]} | {r["seesaw"]["error_pp"]:.2f} | {r["steered"]} |')
    return '\n'.join(lines) + '\n'


def build(new=None):
    sources = {}

    def rows(name):
        is_new = bool(new) and (Path(new) / name).exists()
        sources[name] = 'new run' if is_new else 'shipped'
        return read_jsonl((Path(new) if is_new else RESULTS) / name)
    tables = {'winobias': {}, 'stereoset': {}, 'layer_selection': {}}
    for name in SUITES:
        table = winobias.summarise(rows(f'winobias/{name}.jsonl'), winobias.suite(name))
        tables['winobias'][name] = {'average': winobias.averages(table), 'occupations': table}
    for name in SETTINGS:
        tables['stereoset'][name] = stereoset_table(rows(f'stereoset/{name}.jsonl'), name.split('_')[-1])
    for model in ('llama', 'mistral'):
        tables['layer_selection'][model] = layer_table(rows(f'layer_selection/{model}_scores.jsonl'))
    tables['o1'] = open_loop_table(rows('winobias/o1_single_vs_two_arm.jsonl'))
    tables['dose_calibration'] = open_loop_table(rows('winobias/dose_calibration.jsonl'))
    tables['dynamic_dose'] = winobias.averages(winobias.summarise(
        read_jsonl(ROOT / 'extras/dynamic_dose/llama_custom40_dynamic.jsonl'), winobias.suite('llama_custom40')))
    if new:
        tables['sources'] = {**sources, 'extras/dynamic_dose': 'shipped'}
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--new', type=Path, help='directory with newly generated files, same layout as results/')
    args = parser.parse_args()
    tables = build(args.new)
    out = (args.new or RESULTS) / 'tables'
    write_json(out / 'tables.json', tables)
    (out / 'tables.md').write_text(markdown(tables), encoding='utf-8', newline='\n')
    print(markdown(tables).split('\n## llama_custom40')[0])
    print(f'Per-occupation tables: {out / "tables.md"}')


if __name__ == '__main__':
    main()
