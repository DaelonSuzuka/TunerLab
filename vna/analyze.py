"""Replay a run to vna/build/<product>/<run> with Python 3.10+ and NumPy.

    python vna/analyze.py vna/measurements/AT-600ProII/2026-12-19

Use --banks-only for a completed bank sweep before the mixed checks are available.
The full export preserves both directions and raw S11, without assuming which Z is input.
"""

import argparse
import csv
import hashlib
import html
import itertools
import json
from pathlib import Path

import numpy as np
from capture import plan
from new_run import INSTRUMENT, ROOT

BANKS = ('L', 'C0', 'C1')
FREQ = np.arange(1_840_000, 51_840_001, 100_000)
MARKS = [0, 19, 35, 53, 83, 123, 163, 194, 231, 266, 483]


def manifest(run):
    meta = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    if meta['product'] != run.parent.name or meta['antenna'] not in (0, 1):
        raise ValueError(f'{run}: wrong product directory or antenna')
    if any(meta['instrument'].get(k) != v for k, v in INSTRUMENT.items()):
        raise ValueError(f'{run}: not the KC901C+ cal-off bank sweep')
    return meta


def read_traces(run, meta, name):
    rel = ('banks/' if name in BANKS else 'mixed/') + name + '.log'
    raw = (run / rel).read_bytes()
    if 'sha256' in meta and hashlib.sha256(raw).hexdigest() != meta['sha256'][rel]:
        raise ValueError(f'{rel}: archive checksum mismatch')
    lines = raw.decode('utf-8').splitlines()
    records = [(i, json.loads(line)) for i, line in enumerate(lines) if line.startswith('{')]
    expected = list(plan(name))
    if len(records) != len(expected):
        raise ValueError(f'{rel}: expected {len(expected)} sweeps, got {len(records)}')
    tail = lines[records[-1][0] + 1 :]
    if f'restored C0 L0 Z0 A{meta["antenna"]}' not in tail or tail[-1] != 'final RX, zero forward':
        raise ValueError(f'{rel}: missing final bypass or RX check')
    mode = 's11' if name == 's11' else 's21'
    times = np.empty(len(records))
    samples = np.empty((len(records), len(FREQ)), complex)
    for i, ((line, row), (bank, n, c, l, z)) in enumerate(zip(records, expected)):
        where = f'{rel}:{line + 1}'
        if (row['bank'], row['n'], row['c'], row['l'], row['z']) != (
            bank,
            list(n) if isinstance(n, tuple) else n,
            c,
            l,
            z,
        ):
            raise ValueError(f'{where}: relay plan mismatch')
        times[i] = row['time']
        trace = row['raw']
        if len(trace) != len(FREQ) + 2 or trace[0] != f'$start,{mode},ri' or trace[-1] != '$end':
            raise ValueError(f'{where}: invalid {mode} frame')
        for j, point in enumerate(trace[1:-1]):
            hz, real, imag = point.split(',')
            if hz != f'${FREQ[j]}':
                raise ValueError(f'{where}: wrong frequency at point {j}')
            samples[i, j] = complex(float(real), float(imag))
    if not np.isfinite(times).all() or not (np.diff(times) > 0).all() or not np.isfinite(samples).all():
        raise ValueError(f'{rel}: invalid timestamps or samples')
    print(
        rel,
        len(records),
        'sweeps;',
        *(f'{s}: {sum(line.startswith(s) for line in lines)}' for s in ('NO REPLY JUDI', 'VERIFY', 'REJECT')),
    )
    return times, samples


def normalize(times, samples, states):
    """Divide by the complex bypass response interpolated in time, never across Z."""
    refs = [i for i, (_, _, c, l, _) in enumerate(states) if not (c or l)]
    if refs[0] != 0 or refs[-1] != len(samples) - 1 or (samples[refs] == 0).any():
        raise ValueError('Missing or zero bypass reference')
    ratios = np.ones_like(samples)
    for a, b in itertools.pairwise(refs):
        if b == a + 1:
            continue
        if states[a][-1] != states[b][-1]:
            raise ValueError('Bypass references must bracket one Z position')
        sl = slice(a + 1, b)
        f = ((times[sl] - times[a]) / (times[b] - times[a]))[:, None]
        with np.errstate(divide='raise', invalid='raise'):
            ratios[sl] = samples[sl] / (samples[a] + f * (samples[b] - samples[a]))
    return ratios


def banks(run, meta):
    # Index by bank, direction, relay code, frequency. Zero is unity by definition.
    result = np.ones((3, 2, 128, len(FREQ)), complex)
    for k, name in enumerate(BANKS):
        states = list(plan(name))
        r = normalize(*read_traces(run, meta, name), states)
        if (r == 0).any():
            raise ValueError(f'{name}: null S21 cannot be inverted')
        for i, (_, n, *_rest) in enumerate(states):
            result[k, i // (len(states) // 2), n] = r[i]
    return result


def mixed(run, meta):
    states = list(plan('s21'))
    if states != list(plan('s11')):
        raise ValueError('Mixed S21 and S11 use different states')
    ratios = normalize(*read_traces(run, meta, 's21'), states)
    _, reflection = read_traces(run, meta, 's11')
    return states, ratios, reflection


def components(values):
    return [format(x, '.10g') for v in values for x in (v.real, v.imag)]


def export(out, ratios, checks):
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'banks.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['khz', 'mask', *(f'{b}_{d}_{v}' for b in BANKS for d in ('up', 'down') for v in ('re', 'im'))])
        for j in MARKS:
            for n in range(128):
                w.writerow([FREQ[j] // 1000, n, *components(ratios[:, :, n, j].flat)])
    if checks is not None:
        states, transmission, reflection = checks
        with (out / 'mixed.csv').open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['khz', 'z', 'c', 'l', 's21_re', 's21_im', 's11_raw_re', 's11_raw_im'])
            for j in MARKS:
                for i, (_, _, c, l, z) in enumerate(states):
                    w.writerow([FREQ[j] // 1000, z, c, l, *components((transmission[i, j], reflection[i, j]))])


def equivalents(ratios, frequencies=FREQ):
    # Series X in ohms or shunt B in siemens → apparent µH or pF.
    scale = np.array([100e6, 0.04e12, 0.04e12])[:, None, None, None]
    return (1 / ratios).imag * scale / (2 * np.pi * frequencies)


def analyze(run, banks_only=False):
    run = run.resolve()
    meta = manifest(run)
    ratios = banks(run, meta)
    checks = None if banks_only else mixed(run, meta)
    out = ROOT / 'build' / run.parent.name / run.name
    if banks_only:
        out = out / 'banks-only'
    export(out, ratios, checks)
    data = np.stack([equivalents(ratios), np.angle(ratios, deg=True), 20 * np.log10(abs(ratios))], axis=1)
    page = (ROOT / 'banks.html').read_text(encoding='utf-8')
    label = f'{meta["product"]} · {meta["specimen"]} · {run.name}'
    page = page.replace('DATA_HERE', json.dumps(data.round(7).tolist(), allow_nan=False, separators=(',', ':')))
    (out / 'index.html').write_text(page.replace('__LABEL__', html.escape(label)), encoding='utf-8')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--banks-only', action='store_true')
    args = parser.parse_args()
    print(analyze(args.run, args.banks_only))
