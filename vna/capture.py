"""Safe VNA capture plan and opt-in bench runner.

No hardware-facing dependencies are imported unless --live is explicitly used.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator

_MIXED = (
    (0, 0),
    (0, 2),
    (0, 8),
    (0, 32),
    (0, 64),
    (4, 0),
    (16, 0),
    (32, 0),
    (64, 0),
    (0, 0),
    (1, 1),
    (3, 2),
    (7, 3),
    (12, 5),
    (16, 7),
    (18, 9),
    (22, 10),
    (23, 11),
    (31, 15),
    (32, 16),
    (0, 0),
    (40, 18),
    (63, 31),
    (64, 32),
    (95, 63),
    (96, 64),
    (127, 127),
    (3, 28),
    (48, 4),
    (16, 1),
    (4, 16),
    (0, 0),
    (7, 22),
    (2, 5),
    (26, 3),
    (14, 2),
    (55, 6),
    (19, 8),
    (37, 13),
    (6, 10),
    (11, 3),
    (30, 8),
    (0, 0),
)


def _sweep(bits: int = 7) -> list[int]:
    """Bracket every 16 states with bypass, then retrace in reverse order."""
    up = [0]
    for start in range(1, 1 << bits, 16):
        up.extend(range(start, min(start + 16, 1 << bits)))
        up.append(0)
    return up + up[::-1]


def plan(name: str, bits: int = 7) -> Iterator[tuple[str | int, int | tuple[int, int], int, int, int]]:
    """Yield (bank, n, C, L, Z); seven-bit captures retain their exact historical order."""
    if bits not in (7, 8):
        raise ValueError('Expected seven or eight relay bits per bank')
    if name in ('L', 'C0', 'C1'):
        z = int(name == 'C1')
        for n in _sweep(bits):
            yield (name, n, 0 if name == 'L' else n, n if name == 'L' else 0, z)
        return
    if name in ('s21', 's11'):
        pairs = _MIXED
        if bits == 8:
            pairs += ((128, 1), (1, 128), (128, 128), (255, 255), (129, 2), (2, 129), (160, 7), (7, 160), (0, 0))
        for z in (0, 1):
            for c, l in pairs:
                yield (z, (c, l), c, l, z)
        return
    raise ValueError(f'unknown plan {name!r}; choose L, C0, C1, s21, or s11')


def quiet_detector(sample):
    """Z-30 rfmon read: the VNA itself registers ~10 mV. Firmware RF threshold is 500 mV."""
    import re

    match = re.fullmatch(r'FWD mV: (\d+\.\d+), REF mV: (\d+\.\d+), RF_ON: 0, kHz: \d+, Q: n/a', sample)
    return bool(match) and max(map(float, match.groups())) < 50


def receive(signal, request, *, unkeyed=False):
    import queue

    replies = queue.Queue()
    callback = (lambda: replies.put(True)) if unkeyed else replies.put
    signal.connect(callback)
    try:
        request()
        return replies.get(timeout=1)
    finally:
        signal.disconnect(callback)


class Bench:
    def __init__(self, engine, screen, antenna):
        self.radio = engine['TS-480']
        self.tuner = engine['CalibrationTarget']
        self.screen = screen
        self.antenna = antenna

    def quiet(self):
        # Demand positive RX confirmation and a new detector reading. Never key the radio.
        receive(self.radio.unkeyed, self.radio.check_status, unkeyed=True)
        if receive(self.tuner.rf_received, self.tuner.rf)['fwd'] != 0:
            raise RuntimeError('RF present; not switching relays')

    def shell(self, command):
        import subprocess
        import tempfile
        import time
        from pathlib import Path

        def screen(*args):
            subprocess.run(['screen', '-S', self.screen, '-p', '0', '-X', *args], check=True, timeout=3)

        with tempfile.TemporaryDirectory() as tmp:

            def read(name):
                dest = Path(tmp) / name
                screen('hardcopy', str(dest))
                time.sleep(0.04)
                return dest.read_text(errors='replace').strip()

            before = read('before')
            if not before.endswith('$'):
                raise RuntimeError('Debug shell not at prompt')
            for char in command + '\r':
                screen('stuff', char)
                time.sleep(0.018)
            time.sleep(0.15)
            after = read('after')
            prefix = '$ ' + command + '\n'
            if after == before or prefix not in after or not after.endswith('\n$'):
                raise RuntimeError(f'No fresh echo of {command!r}: {after[-100:]!r}')
            return after.rsplit(prefix, 1)[1][:-2].strip()

    def identify(self, meta):
        # Reusing the interposer preserves its GUID. The daemon may still name the last tuner.
        import os

        port = self.tuner.describe()['port']
        message = b'{"request":"device_info"}'
        fd = os.open(port, os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK)
        try:

            def query():
                if os.write(fd, message) != len(message):
                    raise OSError('Incomplete device_info request')

            reply = receive(self.tuner.handshake_received, query)
        finally:
            os.close(fd)
        expected = (meta['product'], meta['firmware'])
        if (reply['product_name'], reply['firmware_version']) != expected:
            raise RuntimeError('Live JUDI identity does not match manifest')
        if self.shell('ver').splitlines()[0].split() != list(expected):
            raise RuntimeError('Debug shell identity does not match manifest')
        self.quiet()
        self.expect('relays get', 0, 0, 0)

    def expect(self, command, c, l, z):
        wanted = f'(C{c}, L{l}, Z{z}, A{self.antenna})'
        actual = self.shell(command)
        if actual != wanted:
            raise RuntimeError(f'{command}: expected {wanted}, received {actual!r}')

    def put(self, c, l, z):
        self.quiet()
        self.expect(f'relays setall {c} {l} {z}', c, l, z)
        self.expect('relays get', c, l, z)


class VNA:
    def __init__(self, sock):
        self.sock = sock

    def mode(self, command):
        import time

        self.sock.sendall(f'${command}\n'.encode('ascii'))
        time.sleep(0.65)

    def packet(self, command):
        import time

        end = time.monotonic() + 12
        self.sock.sendall(command)
        buf = bytearray()
        while len(buf) < 65000 and time.monotonic() < end:
            self.sock.settimeout(max(0.02, end - time.monotonic()))
            block = self.sock.recv(8192)
            if not block:
                break
            buf.extend(block)
            if buf.endswith(b'$end\n'):
                return buf.decode('ascii').splitlines()
        raise OSError('Truncated VNA response')

    def sweep(self, mode):
        import math

        extra = 'lowlo,' if mode == 's21' else ''
        cmd = f'${mode},run,caloff,ri,{extra}500,ss,1840000,51840000\n'
        trace = self.packet(cmd.encode('ascii'))
        if len(trace) != 503 or trace[0] != f'$start,{mode},ri' or trace[-1] != '$end':
            raise ValueError('Invalid VNA frame')
        for i, line in enumerate(trace[1:-1]):
            hz, re, im = line.split(',')
            if hz != f'${1840000 + i * 100000}' or not all(math.isfinite(float(x)) for x in (re, im)):
                raise ValueError(f'Invalid trace at point {i}')
        return trace


def acquire(name, steps, bench, vna, instrument_id, log):
    import time

    mode = 's11' if name == 's11' else 's21'
    try:
        if vna.packet(b'C') != ['$start,id', '$' + instrument_id, '$end']:
            raise RuntimeError('Wrong VNA')
        try:
            vna.mode(mode + ',init')
            for bank, n, c, l, z in steps:
                bench.put(c, l, z)
                raw = vna.sweep(mode)
                row = {'bank': bank, 'n': n, 'c': c, 'l': l, 'z': z, 'time': time.time(), 'raw': raw}
                print(json.dumps(row), file=log, flush=True)
        finally:
            try:
                vna.mode(mode + ',stop')
            finally:
                bench.put(0, 0, 0)
                print(f'restored C0 L0 Z0 A{bench.antenna}', file=log, flush=True)
    finally:
        vna.mode('local')
    bench.quiet()
    print('final RX, zero forward', file=log, flush=True)


def live(args):
    import socket

    from codex_client import Engine
    from new_run import INSTRUMENT

    run = args.live.resolve()
    meta = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    if meta['product'] != run.parent.name or meta['instrument'] != INSTRUMENT or meta['antenna'] not in (0, 1):
        raise ValueError('Check instrument, product and antenna in manifest')
    path = run / ('mixed' if args.name.startswith('s') else 'banks') / (args.name + '.log')
    if path.exists():
        raise FileExistsError(path)
    engine = Engine(timeout=2)
    try:
        bench = Bench(engine, args.screen, meta['antenna'])
        bench.identify(meta)
        path.parent.mkdir(exist_ok=True)
        with path.open('x', encoding='utf-8', newline='\n') as log:
            try:
                with socket.create_connection((args.vna, args.port), timeout=3) as sock:
                    acquire(args.name, plan(args.name), bench, VNA(sock), args.instrument_id, log)
            except BaseException as exc:
                print('ABORT', type(exc).__name__, file=log, flush=True)
                raise
    finally:
        engine.close()
    print(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=('L', 'C0', 'C1', 's21', 's11'))
    from pathlib import Path

    parser.add_argument(
        '--live',
        type=Path,
        metavar='RUN',
        help='Run on the bench host with codex_client importable. Exclusive bench use; VNA only, no transmitter in RF path. Start in bypass.',
    )
    parser.add_argument('--screen', help='GNU screen session containing the independent debug UART in window 0')
    parser.add_argument('--vna', help='KC901C+ host')
    parser.add_argument('--port', type=int, default=901)
    parser.add_argument('--instrument-id', help='Expected KC901C+ ID, including leading zeros')
    args = parser.parse_args(argv)
    if args.live:
        if not (args.screen and args.vna and args.instrument_id):
            parser.error('--live requires --screen, --vna and --instrument-id')
        live(args)
    else:
        for step in plan(args.name):
            print(json.dumps(step))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
