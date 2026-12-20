"""Start a new immutable measurement directory; never reuse a failed run's name."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INSTRUMENT = {
    'model': 'KC901C+',
    'calibration': 'off',
    'start_hz': 1_840_000,
    'stop_hz': 51_840_000,
    'step_hz': 100_000,
}


def create(run, specimen, firmware, wiring, antenna):
    if not all(s.strip() for s in (specimen, firmware, wiring)) or antenna not in (0, 1):
        raise ValueError('Identify the board, firmware, wiring and selected antenna bank')
    meta = {
        'product': run.parent.name,
        'specimen': specimen,
        'firmware': firmware,
        'wiring': wiring,
        'antenna': antenna,
        'instrument': INSTRUMENT,
    }
    run.mkdir(parents=True, exist_ok=False)
    (run / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('product', help='e.g. AT-200ProII')
    parser.add_argument('run', help='YYYY-MM-DD or YYYY-MM-DD-suffix (repeat, modification, second specimen)')
    for key in ['specimen', 'firmware', 'wiring']:
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--antenna', required=True, type=int, choices=[0, 1], help='shell A index (0 = ANT2, 1 = ANT1)')
    args = parser.parse_args()
    for name in (args.product, args.run):
        if not name or Path(name).name != name or name == '..':
            parser.error('Product and run must each be one directory name')
    print(
        create(ROOT / 'measurements' / args.product / args.run, args.specimen, args.firmware, args.wiring, args.antenna)
    )
