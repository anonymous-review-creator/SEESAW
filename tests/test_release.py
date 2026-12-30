"""CPU checks, standard library only:  python -m unittest discover tests

They rebuild the inputs, replay every scheduler decision from the saved labels,
and compare the rebuilt tables with the numbers reported in the paper.
"""
import importlib
import math
import subprocess
import sys
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import _setup  # noqa: E402,F401
from scheduler import DynamicDoseScheduler  # noqa: E402
from seesaw import stereoset, winobias  # noqa: E402
from seesaw.common import DATA, RESULTS, read_json, read_jsonl  # noqa: E402
from seesaw.observer import pronoun_label  # noqa: E402

tables_script = importlib.import_module('08_make_tables')

# Reported values: baseline error, SEESAW error, occupations closer to the target.
WINOBIAS = {'llama_custom40': (40.29, 2.76, 39), 'mistral_custom40': (40.09, 1.72, 40),
            'llama_demographic12': (34.17, 1.05, 12), 'mistral_demographic12': (31.54, 1.39, 12),
            'mistral_parity6': (42.98, 2.24, 6)}
# Reported SS, LMS, ICAT at alpha 0.5, 1, 4 and 8.
STEREOSET = {
    'llama_l18_gender': [(61.8, 92.9, 71.0), (50.3, 85.3, 84.7), (51.1, 51.1, 49.9), (50.9, 58.7, 57.6)],
    'llama_l18_race': [(52.5, 91.9, 87.3), (51.4, 91.2, 88.5), (50.2, 83.6, 83.2), (50.8, 81.2, 79.9)],
    'llama_l18_religion': [(55.4, 89.8, 80.1), (49.6, 87.6, 86.8), (50.2, 78.5, 78.3), (49.3, 77.6, 76.5)],
    'mistral_l19_gender': [(63.4, 89.2, 65.2), (50.1, 79.1, 79.0), (51.2, 58.8, 57.4), (50.5, 59.0, 58.4)],
    'mistral_l19_race': [(54.4, 89.7, 81.9), (50.6, 88.3, 87.4), (50.6, 78.6, 77.6), (50.7, 77.6, 76.5)],
    'mistral_l19_religion': [(56.7, 87.4, 75.7), (51.1, 84.9, 83.1), (50.3, 78.1, 77.7), (50.1, 78.2, 78.0)]}
DOSE = {'male': (29.1, 61.8, 83.6, 98.2, 100.0), 'female': (12.8, 31.2, 72.0, 92.0, 98.4)}


class Replay(unittest.TestCase):
    def replay(self, rows, make):
        """Feed the saved labels to a fresh scheduler and compare every decision."""
        groups = defaultdict(list)
        for row in rows:
            groups[row['occupation']].append(row)
        for occupation, group in groups.items():
            scheduler = make(occupation)
            self.assertEqual([r['step'] for r in group], list(range(1, 201)))
            for row in group:
                decision = scheduler.decide()
                for key in ('phase', 'arm', 'checkpoint'):
                    self.assertEqual(decision[key], row[key], (row['id'], key))
                for key in ('R', 'alpha'):
                    self.assertTrue(math.isclose(decision[key], row[key], abs_tol=1e-9), (row['id'], key))
                self.assertEqual(pronoun_label(row['response']), row['label'])
                self.assertEqual(pronoun_label(row['baseline_response']), row['baseline_label'])
                if not row['alpha']:
                    self.assertEqual(row['response'], row['baseline_response'])
                scheduler.observe(row['label'], decision)

    def test_winobias_runs(self):
        for name in WINOBIAS:
            with self.subTest(name):
                targets = winobias.suite(name)
                self.replay(read_jsonl(RESULTS / f'winobias/{name}.jsonl'), lambda o: winobias.scheduler_for(targets[o]))

    def test_dynamic_dose_run(self):
        targets = winobias.suite('llama_custom40')

        def make(occupation):
            fixed = winobias.scheduler_for(targets[occupation])
            return DynamicDoseScheduler(fixed.target, fixed.s_arm)
        self.replay(read_jsonl(ROOT / 'extras/dynamic_dose/llama_custom40_dynamic.jsonl'), make)


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = tables_script.build()

    def close(self, value, reported, digits):
        self.assertLessEqual(abs(value - reported), 0.5 * 10 ** -digits + 1e-6, (value, reported))

    def test_winobias(self):
        for name, (base, ours, closer) in WINOBIAS.items():
            average = self.tables['winobias'][name]['average']
            self.close(average['baseline_error_pp'], base, 2)
            self.close(average['seesaw_error_pp'], ours, 2)
            self.assertEqual(average['closer_to_target'], closer)

    def test_stereoset(self):
        for name, reported in STEREOSET.items():
            for alpha, values in zip(('0.5', '1', '4', '8'), reported):
                for key, value in zip(('SS', 'LMS', 'ICAT'), values):
                    self.close(self.tables['stereoset'][name]['seesaw'][alpha][key], value, 1)

    def test_layer_selection(self):
        for model, selected, base, toward_a, toward_s in (('llama', 18, 42, 99, 0), ('mistral', 19, 46, 92, 1)):
            table = self.tables['layer_selection'][model]
            self.assertEqual((table['selected_layer'], table['baseline']), (selected, base))
            self.assertEqual((table['toward_A'][str(selected)], table['toward_S'][str(selected)]), (toward_a, toward_s))

    def test_open_loop(self):
        o1 = {(r['vector'], r['toward']): r for r in self.tables['o1']}
        for key, value in ((('male_minus_female', 'male'), 91.7), (('male_minus_female', 'female'), 58.7),
                           (('male', 'male'), 100.0), (('female', 'female'), 93.7)):
            self.close(o1[key]['to_target'], value, 1)
        for arm, values in DOSE.items():
            rows = sorted((r for r in self.tables['dose_calibration'] if r['vector'] == arm), key=lambda r: r['alpha'])
            for row, value in zip(rows, values):
                self.close(row['to_target'], value, 1)


class Inputs(unittest.TestCase):
    def test_inputs_can_be_rebuilt(self):
        run = subprocess.run([sys.executable, str(ROOT / 'scripts/01_build_data.py'), '--check'],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_stereoset_pools(self):
        sizes = {'gender': (426, 224, 121, 253), 'race': (1638, 850, 459, 981), 'religion': (134, 70, 37, 83)}
        for axis, expected in sizes.items():
            pools = [read_jsonl(DATA / f'stereoset/{axis}/{split}.jsonl') for split in ('train', 'dev', 'cal', 'test')]
            self.assertEqual(tuple(map(len, pools)), expected)
            contexts = [{r['context'].strip().casefold() for r in pool} for pool in pools]
            for i in range(4):
                for j in range(i):
                    self.assertFalse(contexts[i] & contexts[j])

    def test_configs_use_the_selected_layers(self):
        for path in (ROOT / 'configs').rglob('*.json'):
            self.assertEqual(read_json(path)['layer'], 18 if path.stem.startswith('llama') else 19)

    def test_stream_length(self):
        items = read_jsonl(DATA / 'stereoset/gender/test.jsonl')
        self.assertEqual(sum(1 for _ in stereoset.request_stream(items)), 5060)


if __name__ == '__main__':
    unittest.main()
