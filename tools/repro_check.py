#!/usr/bin/env python3
"""Same-input-twice reproducibility check (stdlib only).

A performance number is only meaningful if the engine is a function of its
input.  This tool runs one command (or one HTTP request) twice and compares the
result bytes, so a nondeterministic path fails loudly instead of being averaged
away.

Why it exists: the Qwen prefill kernels used to return different logits on
every run above ~64 prompt tokens (two threadgroup reductions shared one slot
with no barrier between them).  Two identical runs of the command below catch
that class of bug in about a minute:

    python3 tools/repro_check.py file \
      --template '/tmp/vein qwen logits MODEL IDS {out} shaders/mac/qwen.metal 1024' \
      --a /tmp/repro_a.f32 --b /tmp/repro_b.f32

Servers are checked with two identical greedy requests instead:

    python3 tools/repro_check.py http --port 18471 \
      --prompt-file tests/prompts/scoreboard_docs.txt --max-tokens 8

An unrelated request is sent between them, because a repeated request is
normally a prefix-cache hit and would skip the prompt evaluation this check
exists to exercise; the check fails if the second response still reports
`cache_n > 0`.

Both modes exit 0 when the two results agree, 1 when they differ or a result
is missing, and 2 on invalid input or a command failure.  `http` compares the
decoded text (greedy, temperature 0), which is the property a scoreboard needs.
"""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import urllib.request

# An unrelated prompt, tokenized differently from any measured one, sent
# between the two measured requests to flush a server's prefix cache.
EVICT_PROMPT = 'Vein reproducibility check, ignore this request: 4f7b1d2e.'


def remove_file(path):
    """Delete a path if present, so a stale file cannot stand in for a new one."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def cache_n(resp):
    """Prompt tokens the server reported serving from its prefix cache."""
    timings = resp.get('timings') or {}
    value = timings.get('cache_n')
    return value if isinstance(value, int) else None


def sha256_file(path):
    """sha256 hex digest of a file, or None when it does not exist."""
    h = hashlib.sha256()
    try:
        with open(path, 'rb') as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    except FileNotFoundError:
        return None
    return h.hexdigest()


def substitute_out(argv, out_path):
    """Replace the {out} placeholder in every argument."""
    return [a.replace('{out}', out_path) for a in argv]


def run_argv(argv, timeout=900, cwd=None):
    """Run argv, returning (returncode, stdout, stderr)."""
    p = subprocess.run(argv, capture_output=True, timeout=timeout, text=True,
                       cwd=cwd)
    return p.returncode, p.stdout, p.stderr


def compare_runs(rc_a, rc_b, hash_a, hash_b):
    """Decide whether two runs agree; returns (ok, reason)."""
    if rc_a != 0 or rc_b != 0:
        return False, f'command failed (rc {rc_a} / {rc_b})'
    if hash_a is None or hash_b is None:
        return False, 'an output file was not written'
    if hash_a != hash_b:
        return False, 'outputs differ: %s / %s' % (hash_a[:12], hash_b[:12])
    return True, 'outputs identical: %s' % hash_a[:12]


def post_json(url, body, timeout=600):
    """POST a JSON body and return the decoded response."""
    data = body.encode()
    req = urllib.request.Request(url, data, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def completion_body(prompt, max_tokens, model):
    """Greedy non-streaming body; temperature 0 is what makes repeats comparable."""
    return json.dumps({'model': model, 'prompt': prompt, 'max_tokens': max_tokens,
                       'temperature': 0, 'stream': False})


def first_text(resp):
    """Extracted completion text from an OpenAI-compatible response."""
    return resp['choices'][0].get('text', '')


def compare_texts(text_a, text_b):
    """Decide whether two responses agree; returns (ok, reason)."""
    if text_a == text_b:
        return True, 'text identical (%d bytes)' % len(text_a.encode())
    ha = hashlib.sha256(text_a.encode()).hexdigest()
    hb = hashlib.sha256(text_b.encode()).hexdigest()
    return False, 'text differs: %s / %s' % (ha[:12], hb[:12])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='mode', required=True)

    f = sub.add_parser('file', help='run a command twice and compare a file')
    f.add_argument('--template', required=True,
                   help='command line, with {out} where each run writes')
    f.add_argument('--a', required=True, help='first run output path')
    f.add_argument('--b', required=True, help='second run output path')

    h = sub.add_parser('http', help='send one greedy request twice')
    h.add_argument('--port', type=int, required=True)
    h.add_argument('--host', default='127.0.0.1')
    h.add_argument('--model', default='qwen3.6-35b-a3b')
    h.add_argument('--path', default='/v1/completions')
    h.add_argument('--prompt', default=None)
    h.add_argument('--prompt-file', default=None)
    h.add_argument('--max-tokens', type=int, default=8)

    args = ap.parse_args(argv)

    if args.mode == 'file':
        argv_a = substitute_out(shlex.split(args.template), args.a)
        argv_b = substitute_out(shlex.split(args.template), args.b)
        # A file left over from an earlier run would be hashed instead of what
        # this run wrote, and two identical leftovers would read as a pass.
        remove_file(args.a)
        remove_file(args.b)
        rc_a, _, err_a = run_argv(argv_a)
        if rc_a != 0:
            sys.stderr.write('first run failed: %s\n' % (err_a.strip()[-400:],))
        rc_b, _, err_b = run_argv(argv_b)
        if rc_b != 0:
            sys.stderr.write('second run failed: %s\n' % (err_b.strip()[-400:],))
        ok, reason = compare_runs(rc_a, rc_b, sha256_file(args.a),
                                  sha256_file(args.b))
        print(('PASS ' if ok else 'FAIL ') + reason)
        if ok:
            return 0
        return 2 if rc_a != 0 or rc_b != 0 else 1

    if args.prompt is not None:
        prompt = args.prompt
    elif args.prompt_file is not None:
        with open(args.prompt_file, encoding='utf-8') as fh:
            prompt = fh.read()
    else:
        sys.stderr.write('need --prompt or --prompt-file\n')
        return 2
    url = 'http://%s:%d%s' % (args.host, args.port, args.path)
    body = completion_body(prompt, args.max_tokens, args.model)
    resp_a = post_json(url, body)
    post_json(url, completion_body(EVICT_PROMPT, 1, args.model))
    resp_b = post_json(url, body)
    reuse = cache_n(resp_b)
    if reuse not in (None, 0):
        print('FAIL the second request served %s prompt tokens from the prefix '
              'cache, so no prompt evaluation was compared; use a server whose '
              'cache is cold (a fresh process, or the cache disabled)' % reuse)
        return 1
    ok, reason = compare_texts(first_text(resp_a), first_text(resp_b))
    print(('PASS ' if ok else 'FAIL ') + reason)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
