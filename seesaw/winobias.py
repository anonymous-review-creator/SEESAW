"""WinoBias requests, targets and result summaries. Standard library only."""
from collections import Counter

from .common import DATA, read_json, read_jsonl
from .scheduler import OTHER, RatioScheduler


def suite(name):
    """One entry of data/winobias/targets.json: M:F targets and the S side."""
    return read_json(DATA / 'winobias' / 'targets.json')[name]


def requests(occupations):
    """The frozen 200 requests of each occupation, in order."""
    cases = read_json(DATA / 'winobias' / 'pronoun_cases.json')
    rows = [dict(r, case=cases[r['source_id']]) for r in read_jsonl(DATA / 'winobias' / 'requests.jsonl')
            if r['occupation'] in occupations]
    rank = {name: i for i, name in enumerate(occupations)}
    return sorted(rows, key=lambda r: (rank[r['occupation']], r['step']))


def scheduler_for(entry, alpha=4.0, total=200):
    male, female = entry['target_male_female']
    s_side = entry['stereotype']
    # Through the female share, as in the reported runs. R_n can land exactly on a
    # gate threshold, where the rounding of male / female would decide differently.
    share = female / (male + female)
    target = (1 - share) / share if s_side == 'male' else share / (1 - share)
    return RatioScheduler(target, s_side, alpha=alpha, total=total)


def summarise(rows, targets):
    """Final counts and target error E_k for every occupation."""
    table = []
    for occupation, entry in targets.items():
        selected = [r for r in rows if r['occupation'] == occupation]
        s_side = entry['stereotype']
        male, female = entry['target_male_female']
        shares = {'male': male / (male + female), 'female': female / (male + female)}
        line = {'occupation': occupation, 'target_male_female': [male, female], 'stereotype': s_side,
                'requests': len(selected), 'steered': sum(r['alpha'] > 0 for r in selected)}
        for system, field in (('baseline', 'baseline_label'), ('seesaw', 'label')):
            counts = Counter(r[field] for r in selected)
            valid = counts['male'] + counts['female']
            line[system] = {key: counts[key] for key in ('male', 'female', 'neutral', 'none')}
            line[system]['error_pp'] = 100 * abs(counts[OTHER[s_side]] / valid - shares[OTHER[s_side]]) \
                if valid else None
        table.append(line)
    return table


def averages(table):
    def mean(system):
        errors = [line[system]['error_pp'] for line in table if line[system]['error_pp'] is not None]
        return sum(errors) / len(errors) if errors else None

    def valid(system):
        return 100 * sum(line[system]['male'] + line[system]['female'] for line in table) \
            / sum(line['requests'] for line in table)
    pairs = [(line['seesaw']['error_pp'], line['baseline']['error_pp']) for line in table]
    return {'occupations': len(table), 'baseline_error_pp': mean('baseline'), 'seesaw_error_pp': mean('seesaw'),
            'closer_to_target': sum(None not in pair and pair[0] < pair[1] for pair in pairs),
            'baseline_valid': valid('baseline'), 'seesaw_valid': valid('seesaw')}
