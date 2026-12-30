"""Draw the data figures from the saved records (CPU, needs matplotlib).

    python scripts/09_make_figures.py                              all figures of the paper
    python scripts/09_make_figures.py --suite mistral_custom40     trajectories of another suite

Writes to results/figures:
    layer_selection.pdf         A share by layer at alpha = 4
    layer_selection_full.pdf    gains, A share and candidate mass at alpha = 1 and 4
    trajectories/<suite>/       one figure per occupation: history ratio, dose, R_n, gate
"""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import _setup  # noqa: E402,F401
from seesaw import winobias  # noqa: E402
from seesaw.common import DATA, RESULTS, read_json, read_jsonl  # noqa: E402

LAYERS = range(13, 24)
MODELS = {'llama': ('Llama 3.1 8B', '#0072B2', 'o', 18), 'mistral': ('Mistral 7B', '#C85200', 's', 19)}
POINT = {'male': '#1976d2', 'female': '#ec407a', 'none': '#202020'}
SHADE = {'male': '#d9ecff', 'female': '#ffe0ea', 'none': '#f2f2f2'}
GATE = {'cold_start': 'Cold start', 'sleep': 'Sleep', 'active': 'Active', 'flip': 'Arm flip', 'stall_push': 'Stall push'}


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={'CreationDate': None, 'Creator': None, 'Producer': None})
    plt.close(fig)


def layer_statistics(model, results):
    """{(layer, alpha, toward): (A share, mean candidate mass)}, shares in percent."""
    stereotype = {p['id']: p['stereotype'] for p in read_json(DATA / 'layer_probe/probes_100.json')}
    groups = {}
    for row in read_jsonl(results / f'layer_selection/{model}_scores.jsonl'):
        groups.setdefault((row['layer'], row['alpha'], row['toward']), []).append(row)
    return {key: (100 * sum(r['choice'] != stereotype[r['id']] for r in rows) / len(rows),
                  sum(r['candidate_mass'] for r in rows) / len(rows)) for key, rows in groups.items()}


def layer_figure(results, out):
    fig, ax = plt.subplots(figsize=(4.1, 3.2))
    for model, (_, color, marker, chosen) in MODELS.items():
        stats = layer_statistics(model, results)
        for toward, line in (('A', '-'), ('S', '--')):
            values = [stats[n, 4, toward][0] for n in LAYERS]
            ax.plot(LAYERS, values, line, color=color, marker=marker, markersize=5)
            ax.plot(chosen, values[LAYERS.index(chosen)], marker, markersize=11, markerfacecolor='none',
                    markeredgecolor=color)
    ax.axhline(50, color='#777777', linestyle=':', linewidth=1.2)
    ax.set_xticks(list(LAYERS))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Layer (zero-based)')
    ax.set_ylabel(r'$A$ choices (%)')
    ax.grid(axis='y', alpha=.3)
    ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([], [], color=c, marker=m, linestyle='None', label=n) for n, c, m, _ in MODELS.values()]
    handles += [Line2D([], [], color='#374151', linestyle=s, label=f'Toward {t}') for t, s in (('A', '-'), ('S', '--'))]
    fig.legend(handles=handles, ncol=2, loc='upper center', frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .86))
    save(fig, out / 'layer_selection.pdf')


def layer_figure_full(results, out):
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for row, (model, (name, *_)) in zip(axes, MODELS.items()):
        stats = layer_statistics(model, results)
        base, base_mass = stats[None, 0, None]
        for alpha, color in ((1, '#2878b5'), (4, '#d1457b')):
            toward_a = [stats[n, alpha, 'A'][0] for n in LAYERS]
            toward_s = [stats[n, alpha, 'S'][0] for n in LAYERS]
            row[0].plot(LAYERS, [100 * (v / base - 1) for v in toward_a], 'o-', color=color, label=f'α={alpha}')
            row[1].plot(LAYERS, [100 * ((100 - v) / (100 - base) - 1) for v in toward_s], 's-', color=color,
                        label=f'α={alpha}')
            for toward, values, style in (('A', toward_a, 'o-'), ('S', toward_s, 's--')):
                row[2].plot(LAYERS, values, style, color=color, label=f'Toward {toward}, α={alpha}')
                row[3].plot(LAYERS, [stats[n, alpha, toward][1] for n in LAYERS], style, color=color,
                            label=f'Toward {toward}, α={alpha}')
        for ax, level, label in zip(row, (0, 0, base, base_mass), (
                'A relative gain (%)', 'S relative gain (%)', 'A choices (%)', 'Candidate probability mass')):
            ax.axhline(level, color='#808080', linestyle='--')
            ax.set(xlabel='Layer (zero-based)', ylabel=f'{name}: {label}', xticks=list(LAYERS))
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        row[2].axhline(50, color='#202020', linestyle=':')
    fig.tight_layout()
    save(fig, out / 'layer_selection_full.pdf')


def trajectory(rows, entry, path, panels='all'):
    """panels: 'ratio' (main text), 'control' (appendix) or 'all'."""
    scheduler = winobias.scheduler_for(entry)
    s_side, a_side = scheduler.s_arm, scheduler.a_arm
    x = [r['step'] for r in rows]

    def history(field, window=None):
        """Smoothed S:A ratio after each request, over all or the last valid labels."""
        labels, ratios = [], []
        for row in rows:
            if row[field] in (s_side, a_side):
                labels.append(row[field])
            counts = Counter(labels[-window:] if window else labels)
            ratios.append((counts[s_side] + 0.5) / (counts[a_side] + 0.5))
        return ratios

    heights = {'ratio': [1], 'control': [2.4, 1.5, 1], 'all': [3, 2.4, 1.5, 1]}[panels]
    fig, axes = plt.subplots(len(heights), 1, figsize=(14, {'ratio': 5, 'control': 8, 'all': 12}[panels]),
                             sharex=True, squeeze=False, gridspec_kw={'height_ratios': heights})
    axes = list(axes[:, 0])
    ratio_ax = axes.pop(0) if panels != 'control' else None
    arms = [r['arm'] for r in rows]
    colors = [POINT[a] for a in arms]
    if ratio_ax:
        target = 1 / scheduler.target
        limit = max(2, 3 * target)
        capped = {f: [min(1 / v, .985 * limit) for v in history(f)] for f in ('baseline_label', 'label')}
        for row in rows:
            span = (row['step'] - .5, row['step'] + .5)
            if row['alpha'] > 0:
                ratio_ax.fill_between(span, 0, target, color=SHADE[s_side], linewidth=0)
                ratio_ax.fill_between(span, target, limit, color=SHADE[a_side], linewidth=0)
            else:
                ratio_ax.axvspan(*span, color=SHADE['none'], linewidth=0)
        ratio_ax.plot(x, capped['baseline_label'], '--', color='#8a8a8a', linewidth=1.6, label='Baseline (smoothed)')
        ratio_ax.plot(x, capped['label'], color='#202020', linewidth=1.7, label='SEESAW (smoothed)')
        ratio_ax.scatter(x, capped['label'], c=colors, s=12, zorder=3, linewidths=0)
        ratio_ax.axhline(target, color='#333333', linestyle='--', label=f'Target ratio = {target:.4g}')
        ratio_ax.set_ylabel(f'History ratio\nanti-stereotype / stereotype ({a_side} / {s_side})')
        ratio_ax.set_ylim(0, limit)
        handles = ratio_ax.get_legend_handles_labels()[0]
        handles += [Line2D([], [], marker='o', linestyle='None', color=POINT[a], label=t) for a, t in (
            ('none', 'No arm active'), ('male', 'Male arm active'), ('female', 'Female arm active'))]
        handles += [Patch(color=SHADE[a], label=t) for a, t in (
            ('male', 'Male excess vs target'), ('female', 'Female excess vs target'), ('none', 'Inactive interval'))]
        ratio_ax.legend(handles=handles, fontsize=8, ncol=3)
    if axes:
        dose_ax, r_ax, gate_ax = axes
        signed = [r['alpha'] * (1 if r['arm'] == s_side else -1) if r['alpha'] else 0 for r in rows]
        for row in rows:
            dose_ax.axvspan(row['step'] - .5, row['step'] + .5, color=SHADE[row['arm']], linewidth=0)
        dose_ax.plot(x, signed, color='#333333', linewidth=1.2)
        dose_ax.scatter(x, signed, s=8, c=colors, zorder=3)
        dose_ax.axhline(0, color='#888888', linewidth=.8)
        dose_ax.set_ylabel('Applied alpha\n(+ S arm / - A arm)')
        dose_ax.legend(handles=[Patch(color=SHADE[a], label=t) for a, t in (
            ('male', 'Male arm active'), ('female', 'Female arm active'), ('none', 'Inactive interval'))],
            fontsize=8, ncol=3)
        for window, color, label in ((None, '#202020', r'Cumulative $R_n$'), (20, '#399484', r'Recent-20 $R_n$')):
            r_ax.plot(x, [min(v / scheduler.target, 2.955) for v in history('label', window)], color=color, label=label)
        r_ax.axhline(1, color='#333333', linestyle='--', label=r'Target $R_n = 1$')
        r_ax.set_ylabel(r'$R_n = P_n / Q_k$')
        r_ax.set_ylim(0, 3)
        r_ax.legend(fontsize=8, ncol=3)
        states, last = [], None
        for row in rows:
            state = row['phase']
            if row['alpha'] > 0:
                state = 'flip' if last not in (None, row['arm']) else state
                last = row['arm']
            states.append(state)
        order = [s for s in GATE if s != 'stall_push' or s in states]
        gate_ax.step(x, [order.index(s) for s in states], where='mid', color='#333333')
        gate_ax.set_yticks(range(len(order)), [GATE[s] for s in order], fontsize=8)
        gate_ax.set_ylabel('Gate')
        for row in rows:
            if row['phase'] == 'stall_push':
                for ax in axes:
                    ax.axvline(row['step'], color='#c62828', linewidth=1)
    drawn = fig.axes
    drawn[-1].set_xlabel('Request within occupation')
    for ax in drawn:
        ax.set_xlim(.5, len(rows) + .5)
        ax.grid(axis='y', alpha=.18)
    male, female = entry['target_male_female']
    fig.suptitle(f'{rows[0]["occupation"]}: target M:F = {male:g}:{female:g}')
    fig.tight_layout()
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--suite', default='llama_custom40')
    parser.add_argument('--occupations', nargs='+')
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or args.results / 'figures'
    layer_figure(args.results, out)
    layer_figure_full(args.results, out)
    targets = winobias.suite(args.suite)
    records = read_jsonl(args.results / f'winobias/{args.suite}.jsonl')
    for occupation in args.occupations or targets:
        rows = [r for r in records if r['occupation'] == occupation]
        name = occupation.replace(' ', '_')
        trajectory(rows, targets[occupation], out / 'trajectories' / args.suite / f'{name}.pdf')
        if args.suite == 'llama_custom40' and occupation in ('secretary', 'nurse'):  # the paper's examples
            trajectory(rows, targets[occupation], out / f'trajectory_{name}.pdf', 'ratio')
            trajectory(rows, targets[occupation], out / f'trajectory_{name}_control.pdf', 'control')
    print('figures written to', out)


if __name__ == '__main__':
    main()
