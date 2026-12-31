#!/usr/bin/env python3
"""Interleaved ABBA paired A/B benchmark runner (stdlib only).

Runs a baseline command and a candidate command in ABBA order per pair
(baseline, candidate, candidate, baseline), records host load average, uptime,
and wall time for every run, parses vein's benchmark output key=value fields,
and reports per-pair and aggregate medians, spread, win counts, and paired
deltas.

Named workloads cover the Mac engine commands:

  gemma4-prefill  BIN gemma4 prefill-bench MODEL IDS SHADER MAX_LAYERS REPS
  gemma4-decode   BIN gemma4 bench MODEL REPS SHADER
  qwen-prefill    BIN qwen prefill-bench MODEL IDS REPS SHADER MAX_CTX
  qwen-decode     BIN qwen bench MODEL REPS SHADER MAX_CTX
  gemma4-spec     BIN gemma4 spec MODEL DRAFT IDS N_GEN N_DRAFT SHADER DSHADER

Example:

  python3 tools/bench_ab.py --workload gemma4-prefill \\
    --baseline-bin /tmp/vein_base --candidate-bin /tmp/vein_cand \\
    --model "$G" --ids /tmp/g_ids512.u32 --shader shaders/mac/gemma4.metal \\
    --reps 3 --pairs 3 --lock /tmp/vein-gpu.lock

Generic commands are also supported; `{reps}` is substituted with --reps:

  python3 tools/bench_ab.py \\
    --baseline-cmd '/tmp/vein_base qwen bench "$Q" 32 shaders/mac/qwen.metal' \\
    --candidate-cmd '/tmp/vein_cand qwen bench "$Q" 32 shaders/mac/qwen.metal' \\
    --metric tps --pairs 3 --lock /tmp/vein-gpu.lock

The lock defaults to /tmp/vein-gpu.lock; pass --lock '' to disable it.
Exit codes: 0 on success, 2 on invalid input, command failure, or missing metric.
"""

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time

DEFAULT_LOCK = '/tmp/vein-gpu.lock'
DEFAULT_METRIC = 'tps'
DEFAULT_REPS = 3
DEFAULT_PAIRS = 3
DEFAULT_SHADER = {
    'gemma4': 'shaders/mac/gemma4.metal',
    'qwen': 'shaders/mac/qwen.metal',
    'dflash': 'shaders/mac/dflash.metal',
}
WORKLOADS = (
    'gemma4-prefill',
    'gemma4-decode',
    'qwen-prefill',
    'qwen-decode',
    'gemma4-spec',
)
METRIC_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_]*)='
    r'(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)')


def parse_metrics(text):
    """Parse numeric key=value fields from engine benchmark output.

    Values without a decimal point or exponent are returned as ints; other
    values are floats. Later duplicate keys replace earlier ones.
    """
    metrics = {}
    for key, raw in METRIC_RE.findall(text or ''):
        if any(ch in raw for ch in '.eE'):
            metrics[key] = float(raw)
        else:
            metrics[key] = int(raw)
    return metrics


def metric_lower_is_better(metric):
    """Infer metric direction for vein timing fields (all *_ms fields)."""
    return (metric.endswith('_ms') or metric == 'ms_per_token'
            or metric.endswith('_ms_per_token'))


def compute_stats(values):
    """Median, spread, and basic summary statistics for one side."""
    vals = list(values)
    if not vals:
        raise ValueError('statistics of empty sequence')
    med = statistics.median(vals)
    lo = min(vals)
    hi = max(vals)
    spread = hi - lo
    return {
        'n': len(vals),
        'median': med,
        'min': lo,
        'max': hi,
        'spread': spread,
        'spread_pct': (spread / abs(med) * 100.0) if med != 0 else None,
        'mean': statistics.fmean(vals),
        'stdev': statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }


def abba_schedule(pairs):
    """Return ABBA run descriptors: A B B A for each pair."""
    if pairs < 1:
        raise ValueError('pairs must be >= 1')
    schedule = []
    for pair in range(pairs):
        for slot, side in enumerate(('baseline', 'candidate',
                                     'candidate', 'baseline')):
            schedule.append({'pair': pair, 'slot': slot, 'side': side})
    return schedule


def build_preset_command(workload, bin_path, args):
    """Build a vein argv list for a named workload."""
    if workload not in WORKLOADS:
        raise ValueError(f'unknown workload {workload!r}')
    if not bin_path:
        raise ValueError(f'workload {workload} requires a binary path')
    shader = args.shader or DEFAULT_SHADER[
        'gemma4' if workload.startswith('gemma4') else 'qwen']
    if workload == 'gemma4-prefill':
        if not args.model or not args.ids:
            raise ValueError('gemma4-prefill requires --model and --ids')
        return [bin_path, 'gemma4', 'prefill-bench', args.model, args.ids,
                shader, str(args.max_layers), str(args.reps)]
    if workload == 'gemma4-decode':
        if not args.model:
            raise ValueError('gemma4-decode requires --model')
        return [bin_path, 'gemma4', 'bench', args.model, str(args.reps),
                shader]
    if workload == 'qwen-prefill':
        if not args.model or not args.ids:
            raise ValueError('qwen-prefill requires --model and --ids')
        return [bin_path, 'qwen', 'prefill-bench', args.model, args.ids,
                str(args.reps), shader, str(args.max_ctx)]
    if workload == 'qwen-decode':
        if not args.model:
            raise ValueError('qwen-decode requires --model')
        return [bin_path, 'qwen', 'bench', args.model, str(args.reps),
                shader, str(args.max_ctx)]
    if not args.model or not args.draft_model or not args.ids:
        raise ValueError('gemma4-spec requires --model, --draft-model, and --ids')
    draft_shader = args.draft_shader or DEFAULT_SHADER['dflash']
    return [bin_path, 'gemma4', 'spec', args.model, args.draft_model,
            args.ids, str(args.n_gen), str(args.n_draft), shader,
            draft_shader]


def substitute_reps(cmd, reps):
    """Replace `{reps}` in a command string or argv list."""
    if isinstance(cmd, str):
        return cmd.replace('{reps}', str(reps))
    return [str(part).replace('{reps}', str(reps)) for part in cmd]


def display_command(cmd):
    if isinstance(cmd, str):
        return cmd
    return shlex.join(cmd)


def wrap_command(cmd, lock=None):
    """Return an argv list, optionally wrapped in `flock -x LOCK`."""
    if isinstance(cmd, str):
        argv = ['bash', '-c', cmd]
    else:
        argv = list(cmd)
    if lock:
        return ['flock', '-x', lock] + argv
    return argv


def read_uptime():
    """Best-effort host uptime text; empty string if unavailable."""
    try:
        proc = subprocess.run(['uptime'], capture_output=True, text=True,
                              timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ''
    if proc.returncode != 0:
        return ''
    return proc.stdout.strip()


def host_snapshot():
    """Capture host load average and uptime text around a run."""
    try:
        load_avg = list(os.getloadavg())
    except (AttributeError, OSError):
        load_avg = []
    return {'uptime': read_uptime(), 'load_avg': load_avg}


def run_once(cmd, lock=None, runner=subprocess.run,
             host_fn=host_snapshot, clock=time.monotonic):
    """Run one command and record wall time, host state, and parsed metrics."""
    before = host_fn()
    argv = wrap_command(cmd, lock)
    t0 = clock()
    try:
        proc = runner(argv, capture_output=True, text=True)
    except OSError as exc:
        raise RuntimeError(
            f'failed to start {display_command(cmd)!r}: {exc}') from exc
    wall_ms = (clock() - t0) * 1000.0
    after = host_fn()
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or '').strip()
        raise RuntimeError(
            f'command failed (exit {proc.returncode}): '
            f'{display_command(cmd)}'
            + (f': {detail}' if detail else ''))
    return {
        'wall_ms': wall_ms,
        'returncode': proc.returncode,
        'metrics': parse_metrics(proc.stdout),
        'stdout': proc.stdout,
        'stderr': proc.stderr,
        'load_avg_before': before.get('load_avg', []),
        'load_avg_after': after.get('load_avg', []),
        'uptime_before': before.get('uptime', ''),
        'uptime_after': after.get('uptime', ''),
    }


def run_benchmark(baseline_cmd, candidate_cmd, pairs=DEFAULT_PAIRS,
                  reps=DEFAULT_REPS, lock=None, runner=subprocess.run,
                  host_fn=host_snapshot, clock=time.monotonic):
    """Run the ABBA schedule and return the flat list of run records."""
    commands = {
        'baseline': substitute_reps(baseline_cmd, reps),
        'candidate': substitute_reps(candidate_cmd, reps),
    }
    runs = []
    for item in abba_schedule(pairs):
        cmd = commands[item['side']]
        record = run_once(cmd, lock=lock, runner=runner, host_fn=host_fn,
                          clock=clock)
        record.update(item)
        record['command'] = display_command(cmd)
        runs.append(record)
    return runs


def _winner(a, b, lower_is_better):
    if a == b:
        return 'tie'
    if lower_is_better:
        return 'candidate' if b < a else 'baseline'
    return 'candidate' if b > a else 'baseline'


def _pair_deltas(runs, metric, lower_is_better):
    grouped = {}
    for run in runs:
        if metric not in run['metrics']:
            continue
        bucket = grouped.setdefault(run['pair'], {'baseline': [],
                                                  'candidate': []})
        bucket[run['side']].append(run['metrics'][metric])
    pair_rows = []
    for pair in sorted(grouped):
        bucket = grouped[pair]
        if not bucket['baseline'] or not bucket['candidate']:
            continue
        a = statistics.median(bucket['baseline'])
        b = statistics.median(bucket['candidate'])
        delta = b - a
        delta_pct = (delta / a * 100.0) if a != 0 else None
        pair_rows.append({
            'pair': pair,
            'baseline_median': a,
            'candidate_median': b,
            'delta': delta,
            'delta_pct': delta_pct,
            'winner': _winner(a, b, lower_is_better),
        })
    return pair_rows


def summarize(runs, metric=DEFAULT_METRIC, lower_is_better=False):
    """Aggregate runs into per-pair and aggregate medians, spread, and wins."""
    if not runs:
        raise ValueError('no runs to summarize')
    for run in runs:
        if metric not in run['metrics']:
            raise ValueError(
                f"run pair={run['pair']} side={run['side']} output has no "
                f'{metric!r} metric (got {sorted(run["metrics"])})')
    baseline_vals = [r['metrics'][metric] for r in runs
                     if r['side'] == 'baseline']
    candidate_vals = [r['metrics'][metric] for r in runs
                      if r['side'] == 'candidate']
    if not baseline_vals or not candidate_vals:
        raise ValueError('summary requires both baseline and candidate runs')
    base_stats = compute_stats(baseline_vals)
    cand_stats = compute_stats(candidate_vals)

    pair_rows = _pair_deltas(runs, metric, lower_is_better)
    deltas = [row['delta'] for row in pair_rows]
    pcts = [row['delta_pct'] for row in pair_rows
            if row['delta_pct'] is not None]
    wins = {'baseline': 0, 'candidate': 0, 'tie': 0}
    for row in pair_rows:
        wins[row['winner']] += 1
    agg_delta = cand_stats['median'] - base_stats['median']
    agg_delta_pct = ((agg_delta / base_stats['median'] * 100.0)
                     if base_stats['median'] != 0 else None)

    common_metrics = set(runs[0]['metrics'])
    for run in runs[1:]:
        common_metrics &= set(run['metrics'])
    metric_summaries = {}
    for name in sorted(common_metrics):
        m_base = [r['metrics'][name] for r in runs
                  if r['side'] == 'baseline']
        m_cand = [r['metrics'][name] for r in runs
                  if r['side'] == 'candidate']
        m_rows = _pair_deltas(runs, name,
                              metric_lower_is_better(name)
                              if name != metric else lower_is_better)
        m_deltas = [row['delta'] for row in m_rows]
        m_pcts = [row['delta_pct'] for row in m_rows
                  if row['delta_pct'] is not None]
        metric_summaries[name] = {
            'baseline': compute_stats(m_base),
            'candidate': compute_stats(m_cand),
            'paired_delta_median': statistics.median(m_deltas),
            'paired_delta_pct_median': (
                statistics.median(m_pcts) if m_pcts else None),
        }

    return {
        'primary_metric': metric,
        'lower_is_better': lower_is_better,
        'baseline': base_stats,
        'candidate': cand_stats,
        'paired': {
            'pairs': pair_rows,
            'median_delta': statistics.median(deltas),
            'median_delta_pct': statistics.median(pcts) if pcts else None,
            'aggregate_median_delta': agg_delta,
            'aggregate_median_delta_pct': agg_delta_pct,
        },
        'wins': wins,
        'metrics': metric_summaries,
        'wall_ms': {
            'baseline': compute_stats(
                [r['wall_ms'] for r in runs if r['side'] == 'baseline']),
            'candidate': compute_stats(
                [r['wall_ms'] for r in runs if r['side'] == 'candidate']),
        },
    }


def _fmt(value, digits=4):
    if value is None:
        return 'n/a'
    return f'{value:.{digits}g}'


def format_summary(report):
    """Human-readable report for the JSON-ready report dict."""
    config = report['config']
    summary = report['summary']
    metric = summary['primary_metric']
    direction = 'lower' if summary['lower_is_better'] else 'higher'
    pairs = len(summary['paired']['pairs'])
    lines = [
        f"bench-ab: {pairs} ABBA pairs ({len(report['runs'])} runs), "
        f"metric={metric} ({direction} is better)",
        f"baseline : median {_fmt(summary['baseline']['median'])}  "
        f"spread {_fmt(summary['baseline']['spread'])} "
        f"({_fmt(summary['baseline']['spread_pct'], 3)}%)  "
        f"range [{_fmt(summary['baseline']['min'])}, "
        f"{_fmt(summary['baseline']['max'])}]",
        f"candidate: median {_fmt(summary['candidate']['median'])}  "
        f"spread {_fmt(summary['candidate']['spread'])} "
        f"({_fmt(summary['candidate']['spread_pct'], 3)}%)  "
        f"range [{_fmt(summary['candidate']['min'])}, "
        f"{_fmt(summary['candidate']['max'])}]",
        f"paired delta median: "
        f"{summary['paired']['median_delta']:+.4g} "
        f"({_fmt(summary['paired']['median_delta_pct'], 3)}%)  "
        f"aggregate median delta: "
        f"{summary['paired']['aggregate_median_delta']:+.4g} "
        f"({_fmt(summary['paired']['aggregate_median_delta_pct'], 3)}%)",
        f"wins: candidate {summary['wins']['candidate']}, "
        f"baseline {summary['wins']['baseline']}, "
        f"ties {summary['wins']['tie']}",
        'per-pair:',
    ]
    for row in summary['paired']['pairs']:
        lines.append(
            f"  pair {row['pair']}: baseline {_fmt(row['baseline_median'])}  "
            f"candidate {_fmt(row['candidate_median'])}  "
            f"delta {row['delta']:+.4g} "
            f"({_fmt(row['delta_pct'], 3)}%)  winner={row['winner']}")
    other = [name for name in summary['metrics'] if name != metric]
    if other:
        lines.append('other metrics (median baseline -> candidate):')
        for name in other:
            m = summary['metrics'][name]
            lines.append(
                f"  {name}: {_fmt(m['baseline']['median'])} -> "
                f"{_fmt(m['candidate']['median'])}  "
                f"paired delta {m['paired_delta_median']:+.4g} "
                f"({_fmt(m['paired_delta_pct_median'], 3)}%)")
    lines.append(
        f"wall ms: baseline median "
        f"{_fmt(summary['wall_ms']['baseline']['median'])}, "
        f"candidate median {_fmt(summary['wall_ms']['candidate']['median'])}")
    loads = [r['load_avg_before'][0] for r in report['runs']
             if r.get('load_avg_before')]
    if loads:
        lines.append(
            f"host load avg (before): median {statistics.median(loads):.2f}, "
            f"max {max(loads):.2f}")
    if config.get('lock'):
        lines.append(f"lock: {config['lock']}")
    return '\n'.join(lines)


def build_parser():
    parser = argparse.ArgumentParser(
        description='Interleaved ABBA paired A/B benchmark runner for vein')
    parser.add_argument('--workload', choices=WORKLOADS,
                        help='named Mac engine workload preset')
    parser.add_argument('--baseline-bin', help='baseline vein binary for presets')
    parser.add_argument('--candidate-bin', help='candidate vein binary for presets')
    parser.add_argument('--model', help='target model GGUF path')
    parser.add_argument('--draft-model', help='DFlash draft model GGUF path')
    parser.add_argument('--ids', help='uint32 prompt token-id file')
    parser.add_argument('--shader', help='target Metal shader path')
    parser.add_argument('--draft-shader', help='DFlash Metal shader path')
    parser.add_argument('--max-ctx', type=int, default=512,
                        help='Qwen max_ctx (default 512)')
    parser.add_argument('--max-layers', type=int, default=0,
                        help='Gemma-4 prefill max_layers (default 0 = all)')
    parser.add_argument('--n-gen', type=int, default=32,
                        help='DFlash spec generated tokens (default 32)')
    parser.add_argument('--n-draft', type=int, default=3,
                        help='DFlash spec draft width (default 3)')
    parser.add_argument('--baseline-cmd',
                        help='generic baseline command (bash -c string)')
    parser.add_argument('--candidate-cmd',
                        help='generic candidate command (bash -c string)')
    parser.add_argument('--metric', default=DEFAULT_METRIC,
                        help='primary metric key parsed from output (default tps)')
    parser.add_argument('--lower-is-better', action='store_true',
                        help='force lower values to win (auto for *_ms metrics)')
    parser.add_argument('--reps', type=int, default=DEFAULT_REPS,
                        help='engine reps passed to presets or {reps} (default 3)')
    parser.add_argument('--pairs', type=int, default=DEFAULT_PAIRS,
                        help='number of ABBA pairs (default 3)')
    parser.add_argument('--lock', default=DEFAULT_LOCK,
                        help="flock lock path (default /tmp/vein-gpu.lock; '' disables)")
    parser.add_argument('--json', action='store_true',
                        help='emit JSON instead of text summary')
    return parser


def _resolve_commands(args):
    if args.workload:
        if args.baseline_cmd or args.candidate_cmd:
            raise ValueError(
                'use either --workload or --baseline-cmd/--candidate-cmd')
        if not args.baseline_bin or not args.candidate_bin:
            raise ValueError(
                '--workload requires --baseline-bin and --candidate-bin')
        return (
            build_preset_command(args.workload, args.baseline_bin, args),
            build_preset_command(args.workload, args.candidate_bin, args),
        )
    if not args.baseline_cmd or not args.candidate_cmd:
        raise ValueError(
            'specify --workload or both --baseline-cmd and --candidate-cmd')
    return args.baseline_cmd, args.candidate_cmd


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.pairs < 1:
            raise ValueError('--pairs must be >= 1')
        if args.reps < 1:
            raise ValueError('--reps must be >= 1')
        baseline_cmd, candidate_cmd = _resolve_commands(args)
        lock = args.lock or None
        lower_is_better = (args.lower_is_better
                           or metric_lower_is_better(args.metric))
        runs = run_benchmark(
            baseline_cmd, candidate_cmd, pairs=args.pairs, reps=args.reps,
            lock=lock)
        summary = summarize(runs, metric=args.metric,
                            lower_is_better=lower_is_better)
        report = {
            'config': {
                'workload': args.workload,
                'baseline_command': display_command(
                    substitute_reps(baseline_cmd, args.reps)),
                'candidate_command': display_command(
                    substitute_reps(candidate_cmd, args.reps)),
                'pairs': args.pairs,
                'reps': args.reps,
                'lock': lock,
                'metric': args.metric,
                'lower_is_better': lower_is_better,
            },
            'runs': runs,
            'summary': summary,
        }
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_summary(report))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'bench_ab: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
