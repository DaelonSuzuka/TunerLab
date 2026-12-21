import contextlib
import importlib.util
import io
import json
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('capture', Path(__file__).with_name('capture.py'))
capture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capture)


class PlanTests(unittest.TestCase):
    def test_historical_sweep_shape(self):
        for name in ('L', 'C0', 'C1'):
            steps = list(capture.plan(name))
            self.assertEqual(len(steps), 272)
            self.assertEqual(steps[0][1], 0)
            self.assertEqual(steps[16][1], 16)
            self.assertEqual(steps[17][1], 0)
            self.assertEqual(steps[18][1], 17)
            self.assertEqual(steps[135][1], 0)
            self.assertEqual(steps[136][1], 0)
            self.assertEqual(steps[-1][1], 0)
            self.assertEqual({x[0] for x in steps}, {name})
        self.assertEqual({x[4] for x in capture.plan('C0')}, {0})
        self.assertEqual({x[4] for x in capture.plan('C1')}, {1})
        self.assertTrue(all(x[2:4] == (0, x[1]) for x in capture.plan('L')))

    def test_mixed_exact_order_and_two_banks(self):
        for name in ('s21', 's11'):
            steps = list(capture.plan(name))
            self.assertEqual(len(steps), 86)
            self.assertEqual([x[1] for x in steps[:43]], list(capture._MIXED))
            self.assertEqual([x[1] for x in steps[43:]], list(capture._MIXED))
            self.assertEqual([x[4] for x in steps[:43]], [0] * 43)
            self.assertEqual([x[4] for x in steps[43:]], [1] * 43)
            self.assertEqual((steps[1][2], steps[1][3]), (0, 2))

    def test_z30_sweep(self):
        for name in ('L', 'C0', 'C1'):
            steps = list(capture.plan(name, 8))
            self.assertEqual(len(steps), 544)
            self.assertEqual(steps, steps[::-1])
            self.assertEqual([n for _, n, *_ in steps[:272] if n], list(range(1, 256)))
        mixed = list(capture.plan('s21', 8))
        self.assertEqual(mixed, list(capture.plan('s11', 8)))
        self.assertEqual(len(mixed), 104)
        for side in (0, 1):
            rows = [(c, l) for *_, c, l, z in mixed if z == side]
            self.assertEqual(rows[:43], list(capture._MIXED))
            self.assertEqual(rows[-1], (0, 0))
            self.assertIn((255, 255), rows)

    def test_z30_vna_stimulus(self):
        sample = 'FWD mV: 9.094, REF mV: 10.719, RF_ON: 0, kHz: 42418, Q: n/a'
        self.assertTrue(capture.quiet_detector(sample))
        for old, new in [('9.094', '50.000'), ('10.719', '50.001'), ('ON: 0', 'ON: 1'), ('n/a', '0.002')]:
            self.assertFalse(capture.quiet_detector(sample.replace(old, new)))

    def test_unknown_plan_fails(self):
        with self.assertRaises(ValueError):
            list(capture.plan('other'))

    def test_cli_is_offline_and_emits_json_lines(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(capture.main(['s21']), 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(len(lines), 86)
        self.assertEqual(json.loads(lines[0]), [0, [0, 0], 0, 0, 0])

    def test_plan_generator_is_repeatable(self):
        self.assertEqual(list(capture.plan('L')), list(capture.plan('L')))


if __name__ == '__main__':
    unittest.main()
