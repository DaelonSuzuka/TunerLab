"""Compare two independent runs at the same raw relay codes and 11 simulator frequencies.

    python vna/compare.py RUN_A RUN_B

Keeps Z labels electrical-code exact: Z0 need not put C on the same side on different boards.
Repeat spread is the larger within-run |up-down|, not an uncertainty bound.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from analyze import BANKS, FREQ, MARKS, ROOT, banks, equivalents, manifest


def compare(left, right):
    runs = [left.resolve(), right.resolve()]
    names, samples = [], []
    for run in runs:
        meta = manifest(run)
        output = 'single output' if meta['antenna'] is None else f'A{meta["antenna"]}'
        names.append(f'{meta["product"]} · {meta["specimen"]} · {run.name} · {output}')
        samples.append(banks(run, meta)[:, :, :, MARKS])
    common = min(s.shape[2] for s in samples)
    samples = [s[:, :, :common] for s in samples]
    values = np.stack(samples)  # specimen, bank, direction, code, frequency
    means = values.mean(axis=2)
    delta = abs(means[1] - means[0])
    repeat = abs(values[:, :, 1] - values[:, :, 0]).max(axis=0)
    equiv = [equivalents_at_marks(x) for x in samples]
    out = ROOT / 'build' / 'comparisons' / '-vs-'.join(f'{r.parent.name}_{r.name}' for r in runs)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'difference.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['khz', 'bank', 'code', 'a_re', 'a_im', 'b_re', 'b_im', 'abs_delta', 'max_repeat'])
        for k, bank in enumerate(BANKS):
            for j, m in enumerate(MARKS):
                for code in range(common):
                    a, b = means[:, k, code, j]
                    writer.writerow(
                        [
                            FREQ[m] // 1000,
                            bank,
                            code,
                            a.real,
                            a.imag,
                            b.real,
                            b.imag,
                            delta[k, code, j],
                            repeat[k, code, j],
                        ]
                    )
    data = {
        'names': names,
        'freq': (FREQ[MARKS] / 1e6).tolist(),
        'banks': BANKS,
        'equiv': np.stack(equiv).round(7).tolist(),
        'delta': delta.round(8).tolist(),
        'repeat': repeat.round(8).tolist(),
    }
    text = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    page = (
        (ROOT / 'compare.html')
        .read_text(encoding='utf-8')
        .replace('__LAST__', str(common - 1))
        .replace('DATA_HERE', text)
    )
    (out / 'index.html').write_text(page, encoding='utf-8')
    return out


def equivalents_at_marks(values):
    return equivalents(values, FREQ[MARKS])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('a', type=Path)
    parser.add_argument('b', type=Path)
    args = parser.parse_args()
    print(compare(args.a, args.b))
