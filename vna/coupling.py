"""Replay S11 coil-pair predictions against three loads, in both cascade orders.

Compare the errors, not the smaller of them in isolation: the actual board order
should be fixed independently. This is a fixture consistency test, not a VNA calibration.
"""

import argparse
import ast
import csv
import itertools
from pathlib import Path

import numpy as np

coils = [1 << i for i in range(7)]
pairs = list(itertools.combinations(coils, 2))
frequencies = list(range(1000200, 14000201, 500000))


def load(file):
    rows = []
    for line in file.read_text().splitlines():
        if line.startswith('STATE '):
            _, p, m, *rest = line.split()
            assert ' '.join(rest[:-1]) == f'(C0, L{m}, Z0, A0)'
            rows.append((int(p), int(m), float(rest[-1]), []))
        if line.startswith('$s11,run'):
            packet = ast.literal_eval(line.split(' ', 1)[1]).decode().splitlines()
            assert packet[0] == '$start,s11,ri' and packet[-1] == '$end'
            ri = [l[1:].split(',') for l in packet[1:-1]]
            assert [int(x[0]) for x in ri] == frequencies
            rows[-1][3].append([complex(float(a), float(b)) for f, a, b in ri])
    assert all(len(s) == 3 for p, m, t, s in rows)
    return [(p, m, t, np.array(s)) for p, m, t, s in rows]


def transform(x, y, z):
    a, b, c = x
    u, v, w = y
    P = (z - a) * (b - c) * (v - u)
    Q = (z - c) * (b - a) * (v - w)
    return (P * w - Q * u) / (P - Q)


def sample(rows, p, m, at):
    runs = [(t, np.mean(s, axis=0)) for n, k, t, s in rows if n == p and k == m]
    if len(runs) == 1:
        return runs[0][1]
    for (t0, y0), (t1, y1) in itertools.pairwise(runs):
        if t0 <= at <= t1:
            return y0 + (at - t0) / (t1 - t0) * (y1 - y0)
    raise ValueError((p, m, at))


def project(rows, a, b):
    byport = []
    for p in [1, 2, 3]:
        (t,) = [ts for n, m, ts, s in rows if p == n and m == a + b]
        byport.append([sample(rows, p, k, t) for k in (0, a, b, a + b)])
    x, u, v, y = np.array(byport).transpose(1, 0, 2)
    pred1 = transform(x, u, v)
    pred2 = transform(x, v, u)
    return x, u, v, y, pred1, pred2


def score(folder, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    table = []
    raw = []
    for name in ['forward', 'reverse']:
        rows = load(folder / (name + '.log'))
        for p in [1, 2, 3]:
            assert sorted(m for n, m, _, _ in rows if n == p) == sorted([0] * 5 + coils * 2 + [a + b for a, b in pairs])
        for a, b in pairs:
            x, u, v, y, ab, ba = project(rows, a, b)
            assert np.allclose(transform(x, u, x), u)
            norm = lambda z: np.sqrt(np.mean(abs(z) ** 2, axis=0))
            i, j = a.bit_length(), b.bit_length()
            e1, e2 = norm(ab - y), norm(ba - y)
            sa, sb = np.median(e1), np.median(e2)
            assert np.all(np.isfinite([e1, e2]))
            table.append([name, i, j, j - i, sa, sb, min(sa, sb), np.median(norm(ab - ba)), np.median(norm(ab - v))])
            for ix, hz in enumerate(frequencies):
                for p in range(3):
                    raw.append(
                        [name, i, j, hz, p + 1]
                        + [q for vv in (x, u, v, y, ab, ba) for q in (vv[p, ix].real, vv[p, ix].imag)]
                    )
    with (outdir / 'scores.csv').open('w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['run', 'i', 'j', 'gap', 'i_outer', 'j_outer', 'smaller', 'order_difference', 'i_step'])
        w.writerows(table)
    with (outdir / 'vectors.csv').open('w', newline='') as out:
        w = csv.writer(out)
        w.writerow(
            ['run', 'i', 'j', 'hz', 'port']
            + [
                k + '_' + part
                for k in ['bypass', 'i', 'j', 'observed', 'i_outer', 'j_outer']
                for part in ['real', 'imag']
            ]
        )
        w.writerows(raw)
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    run = parser.parse_args().run.resolve()
    outdir = Path(__file__).resolve().parent / 'build' / run.parent.name / run.name / 'coupling'
    score(run / 'coupling', outdir)
    print(outdir)
