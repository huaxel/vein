#!/usr/bin/env python3
"""Speed A/B helpers for tools/rf09_decode_nll.sh.

  speed_ab.py run LOAD_JSON -- COMMAND...   run COMMAND, record machine load
  speed_ab.py compare dflash|decode-gen OUT_DIR ROUNDS

"run" belongs inside the GPU lock. It records GPU use just before and after the
command (during it, the command itself is the load), CPU use by everything else
while it ran, and the GPU clock and temperature range. It exits with the
command's status. A run is busy when other processes used more than BUSY_CPU
cores (1.0) or the GPU was more than BUSY_GPU percent busy (10) before or after.
GPU work by others that starts and ends within the run is NOT seen.

"compare" reads OUT_DIR/speed-NAME-{off,on}-I.log and .load.json, with two runs
per side and round. A gain is resolved by an exact one-sided rank test at 0.05.
Two runs per side cannot reach 0.05 (best case 1/6), so there the rule is that
every on run beats every off run.

Exit of compare: 0 gain resolved, 1 no gain resolved, 2 unreadable logs,
3 no gain resolved and a run was busy or had no load record (inconclusive).
"""

import glob
import itertools
import json
import math
import os
import re
import resource
import statistics
import subprocess
import sys
import threading
import time

ALPHA = 0.05
NUM = r'([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)'
MS = {
    'dflash': re.compile(r'^dflash: .*; mean ' + NUM + ' ms', re.M),
    # the step median, not the prep median later in the line
    'decode-gen': re.compile(r'^decode step [^;]*median ' + NUM + ' ms', re.M),
}
PER_PASS = re.compile(r'^dflash: .* passes = ' + NUM + ' per pass;', re.M)
PASS_MEDIAN = re.compile(r'^per pass ms: median ' + NUM + ';', re.M)
ACCEPTED = re.compile(r'^dflash: .*in ' + NUM + ' passes .*drafts accepted '
                      + NUM + '/', re.M)


def accepted_per_pass(text):
    """Accepted drafts per pass, from the same line as the token counts."""
    found = ACCEPTED.findall(text)
    if not found:
        return None
    passes, accepted = found[-1]
    passes = float(passes)
    return float(accepted) / passes if passes else None


def cpu_busy_seconds():
    """CPU seconds used by all processes since boot, or None."""
    try:
        with open('/proc/stat') as f:
            v = [int(x) for x in f.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    # user nice system idle iowait irq softirq steal
    return (sum(v[:8]) - v[3] - v[4]) / os.sysconf('SC_CLK_TCK')


def read_number(pattern):
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path) as f:
                return float(f.read())
        except (OSError, ValueError):
            continue
    return None


DEVICE = '/sys/class/drm/card[0-9]*/device/'


def gpu_busy(seconds):
    """Mean GPU busy percent over a short window, or None.

    LOAD_SAMPLE_S=0 takes a single reading instead of averaging, so the GPU-free
    tests stay fast; real runs use the default 1 s window.
    """
    if seconds <= 0:
        return read_number(DEVICE + 'gpu_busy_percent')
    got = []
    for _ in range(5):
        time.sleep(seconds / 5)
        got.append(read_number(DEVICE + 'gpu_busy_percent'))
    got = [g for g in got if g is not None]
    return statistics.mean(got) if got else None


def children_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def span(values):
    values = [v for v in values if v is not None]
    return [min(values), max(values)] if values else None


def run(load_path, command):
    window = float(os.environ.get('LOAD_SAMPLE_S', '1'))
    before = gpu_busy(window)
    clocks, temps = [], []
    done = threading.Event()

    def sample():
        while True:
            clocks.append(read_number(DEVICE + 'hwmon/hwmon*/freq1_input'))
            temps.append(read_number(DEVICE + 'hwmon/hwmon*/temp1_input'))
            if done.wait(0.5):
                return

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    cpu0, own0, t0 = cpu_busy_seconds(), children_cpu(), time.monotonic()
    rc = subprocess.run(command).returncode
    wall = time.monotonic() - t0
    own, cpu1 = children_cpu() - own0, cpu_busy_seconds()
    done.set()
    sampler.join()
    after = gpu_busy(window)

    other = None
    if cpu0 is not None and cpu1 is not None and wall > 0:
        other = max(0.0, (cpu1 - cpu0 - own) / wall)
    clock, temp = span(clocks), span(temps)
    known = None not in (before, after, other)
    limit_cpu = float(os.environ.get('BUSY_CPU', '1'))
    limit_gpu = float(os.environ.get('BUSY_GPU', '10'))
    load = {
        'gpu_busy_before': before,
        'gpu_busy_after': after,
        'other_cpu_cores': other,
        'gpu_mhz': clock and [c / 1e6 for c in clock],
        'gpu_temp_c': temp and [t / 1e3 for t in temp],
        'wall_s': wall,
        'busy': (other > limit_cpu or max(before, after) > limit_gpu)
                if known else None,
    }
    with open(load_path, 'w') as f:
        json.dump(load, f, indent=1)
    print('machine load: ' + describe(load), flush=True)
    return rc if rc >= 0 else 128 - rc


def describe(load):
    def num(key, fmt):
        return 'unknown' if load[key] is None else fmt % load[key]

    def rng(key):
        return 'unknown' if load[key] is None else '%.0f-%.0f' % tuple(load[key])

    state = {True: 'BUSY', False: 'quiet', None: 'UNKNOWN'}[load['busy']]
    return ('%s; GPU before %s after %s; other CPU %s cores; GPU MHz %s, C %s'
            % (state, num('gpu_busy_before', '%.0f%%'),
               num('gpu_busy_after', '%.0f%%'),
               num('other_cpu_cores', '%.2f'), rng('gpu_mhz'),
               rng('gpu_temp_c')))


def rank_p(off, on):
    """Exact one-sided p that 'on' is this much faster (lower ms) by chance."""
    pool = off + on
    ranks = [sum(y < x for y in pool) + (sum(y == x for y in pool) + 1) / 2
             for x in pool]
    seen = sum(ranks[len(off):])
    sums = [sum(c) for c in itertools.combinations(ranks, len(on))]
    return sum(s <= seen for s in sums) / len(sums)


def resolved(off, on):
    best = 1 / math.comb(len(off) + len(on), len(on))
    return rank_p(off, on) <= max(ALPHA, best)


def choose_basis(name, means, medians):
    """One metric for both sides of the A/B, and its label.

    DFlash's printed mean covers every pass, so one slow pass moves it; the
    per-pass median does not. The median exists only in newer hosts, and a
    ratio is only meaningful between like numbers, so it is used for dflash
    only when every run has it.
    """
    if name == 'dflash' and None not in medians['off'] + medians['on']:
        return medians, 'median pass ms, per pass'
    return means, 'mean ms, per token'


def last(regex, text):
    found = regex.findall(text)
    return float(found[-1]) if found else None


def compare(name, out, rounds):
    means = {'off': [], 'on': []}
    per_pass = {'off': [], 'on': []}
    medians = {'off': [], 'on': []}
    accepted = {'off': [], 'on': []}
    suspect = []
    for side in means:
        for i in range(1, 2 * rounds + 1):
            label = '%s-%s-%d' % (name, side, i)
            stem = os.path.join(out, 'speed-' + label)
            try:
                with open(stem + '.log') as f:
                    text = f.read()
            except OSError:
                text = ''
            value = last(MS[name], text)
            if value is None:
                print('speed %s: could not read ms from %s.log' % (name, stem))
                return 2
            means[side].append(value)
            per_pass[side].append(last(PER_PASS, text))
            accepted[side].append(accepted_per_pass(text))
            medians[side].append(last(PASS_MEDIAN, text))
            try:
                with open(stem + '.load.json') as f:
                    busy = json.load(f)['busy']
            except (OSError, ValueError, KeyError):
                busy = None
            if busy is not False:
                suspect.append('%s-%d %s' % (side, i,
                                             'busy' if busy else 'unknown'))
    series, basis = choose_basis(name, means, medians)
    off, on = series['off'], series['on']
    gain = resolved(off, on)
    mo, mn = statistics.median(off), statistics.median(on)
    print('speed %s [%s]: off %.2f ms [%.2f-%.2f], on %.2f ms [%.2f-%.2f], '
          'median %+.1f%%, %d runs per side, p=%.3f: %s'
          % (name, basis, mo, min(off), max(off), mn, min(on), max(on),
             (mn / mo - 1) * 100, len(off), rank_p(off, on),
             'gain resolved' if gain else 'NO gain resolved (runs overlap)'))
    if 1 / math.comb(len(off) + len(on), len(on)) > ALPHA:
        print('speed %s: %d runs per side cannot reach p<=%.2f (best case '
              '%.3f); raise SPEED_ROUNDS before calling this significant'
              % (name, len(off), ALPHA, 1 / math.comb(len(off) + len(on),
                                                      len(on))))
    if name == 'dflash':
        for title, data, note in (
                ('tokens/pass', per_pass, ' (this prompt only)'),
                ('accepted/pass', accepted, ' (this prompt only)'),
                ('median pass ms', medians, '')):
            if None not in data['off'] + data['on']:
                print('dflash %s: off %s, on %s%s' % (
                    title, ' '.join('%.2f' % x for x in data['off']),
                    ' '.join('%.2f' % x for x in data['on']), note))
    if suspect:
        print('speed %s: load not quiet in: %s' % (name, ', '.join(suspect)))
    if gain:
        return 0
    return 3 if suspect else 1


def main(argv):
    if len(argv) >= 4 and argv[0] == 'run' and argv[2] == '--':
        return run(argv[1], argv[3:])
    if len(argv) == 4 and argv[0] == 'compare' and argv[1] in MS:
        return compare(argv[1], argv[2], int(argv[3]))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
