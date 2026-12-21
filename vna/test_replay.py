import csv
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import analyze
import capture
import compare
from new_run import ROOT, create

RUN = ROOT / 'measurements/AT-600ProII/2026-12-19'


class Replay(unittest.TestCase):
    def test_firmware_tables(self):
        # SHA-256 of the LF CSVs shipped in AT-600ProIIv2 9f18936, not computed from the archive.
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            meta = analyze.manifest(RUN)
            out = Path(tmp)
            analyze.export(out, analyze.banks(RUN, meta), analyze.mixed(RUN, meta))
            for filename, expected in [
                ('banks.csv', '65f2e9131216a8669ceb413e6757df53139473094ecc0bc9724a9c6789781d12'),
                ('mixed.csv', '079ecaace4d04d8d21a1423467e28625b020e3eea6fa7ff351d950e3e8c7d5e0'),
            ]:
                self.assertEqual(hashlib.sha256((out / filename).read_bytes()).hexdigest(), expected)

    def test_held_out_transmission(self):
        import numpy as np

        with redirect_stdout(io.StringIO()):
            meta = analyze.manifest(RUN)
            ratios = analyze.banks(RUN, meta)
            checks = analyze.mixed(RUN, meta)
        states, obs, ideal, measured = analyze.predict_mixed(ratios, checks)
        self.assertEqual(len(states), 60)
        self.assertTrue((states[:, :2] > 0).all())
        j = list(analyze.FREQ).index(28_440_000)
        # Independent AT-600 sim/validate.py output at 28.44 MHz.
        self.assertAlmostEqual(np.median(abs(obs[:, j] - ideal[:, j])), 0.1756, places=4)
        self.assertAlmostEqual(np.median(abs(obs[:, j] - measured[:, j])), 0.0257, places=4)

    def test_z30_single_output_archive(self):
        import numpy as np

        run = ROOT / 'measurements/Z-30/2026-12-21'
        with redirect_stdout(io.StringIO()):
            meta = analyze.manifest(run)
            ratios = analyze.banks(run, meta)
            states, tx, raw = analyze.mixed(run, meta)
        self.assertEqual(ratios.shape, (3, 2, 256, 501))
        self.assertTrue(np.all(ratios[:, :, 255] != 1))
        # This specimen's two commanded Z positions were nearly indistinguishable.
        # Preserve that observation, not an expectation for future hardware.
        pairs = [
            {n: raw[i] for i, (_, n, c, l, z) in enumerate(states) if z == side and 0 < max(c, l) < 128 and c * l}
            for side in (0, 1)
        ]
        self.assertEqual(len(pairs[0]), 30)
        delta = np.abs([row - pairs[1][n] for n, row in pairs[0].items()])
        self.assertAlmostEqual(np.median(delta), 0.00060828, places=7)
        self.assertIn('topology', meta['warning'])
        settings, obs, ideal, measured = analyze.predict_mixed(ratios, (states, tx, raw))
        self.assertEqual(len(settings), 76)
        self.assertTrue((np.median(abs(obs - measured), axis=0) < np.median(abs(obs - ideal), axis=0)).all())

    def test_second_specimen(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            other = root / 'AT-200ProII' / 'synthetic'
            create(other, 'synthetic', 'test', 'fixture', 0)
            with self.assertRaises(FileExistsError):
                create(other, 'replacement', 'test', 'fixture', 0)
            shutil.copytree(RUN / 'banks', other / 'banks')
            path = other / 'banks' / 'L.log'
            lines = path.read_text().splitlines()
            i = next(i for i, line in enumerate(lines) if line.startswith('{') and json.loads(line)['n'] == 1)
            row = json.loads(lines[i])
            row['raw'][1] = '$1840000,0.1,0.2'
            lines[i] = json.dumps(row)
            path.write_text('\n'.join(lines))
            (root / 'compare.html').write_text('DATA_HERE')
            with patch.object(compare, 'ROOT', root):
                out = compare.compare(RUN, other)
            with (out / 'difference.csv').open() as f:
                changed = [(r['khz'], r['bank'], r['code']) for r in csv.DictReader(f) if float(r['abs_delta'])]
            self.assertEqual(changed, [('1840', 'L', '1')])
            meta = analyze.manifest(other)
            path.write_text('\n'.join(lines[:-1]))
            with self.assertRaisesRegex(ValueError, 'final'):
                analyze.read_traces(other, meta, 'L')
            row['c'] = 2
            lines[i] = json.dumps(row)
            path.write_text('\n'.join(lines))
            with self.assertRaisesRegex(ValueError, 'relay plan'):
                analyze.read_traces(other, meta, 'L')

    def test_bad_packet_restores_and_releases_without_success_marker(self):
        bench = Mock(antenna=0)
        vna = Mock()
        vna.packet.return_value = ['$start,id', '$123', '$end']
        vna.sweep.side_effect = ValueError('bad frame')
        log = io.StringIO()
        with self.assertRaisesRegex(ValueError, 'bad frame'):
            capture.acquire('L', [('L', 1, 0, 1, 0)], bench, vna, '123', log)
        bench.put.assert_called_with(0, 0, 0)
        vna.mode.assert_called_with('local')
        self.assertNotIn('final RX', log.getvalue())

    def test_radio_and_echo_interlocks(self):
        bench = capture.Bench({'TS-480': Mock(), 'CalibrationTarget': Mock()}, 'unused', 0)
        bench.shell = Mock(return_value='(C9, L0, Z0, A0)')
        with (
            patch.object(capture, 'receive', side_effect=[True, {'fwd': 0.01}]),
            self.assertRaisesRegex(RuntimeError, 'RF present'),
        ):
            bench.put(19, 0, 0)
        bench.shell.assert_not_called()
        with (
            patch.object(capture, 'receive', side_effect=[True, {'fwd': 0}]),
            self.assertRaisesRegex(RuntimeError, 'C19'),
        ):
            bench.put(19, 0, 0)
