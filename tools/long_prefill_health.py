#!/usr/bin/env python3
"""Measure /health latency while a long completion prompt prefills.

Usage:
  VEIN_TEST_LD_LIBRARY_PATH=... python3 tools/long_prefill_health.py HOST [RUNS]

Starts HOST serve on a free loopback port with the default Qwen4 model paths
(or VEIN_TEST_SHARD1/SHARD2/DFLASH), sends an 8,823-token completion prompt,
and records /health request latency until the completion finishes. Each run
prints one JSON object with prompt timings and health latency samples.
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time

HOST = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('VEIN_TEST_HOST')
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SHARD1 = os.environ.get(
    'VEIN_TEST_SHARD1',
    '/mnt/ai_models/models/gufo-qwen4-q4kxl/UD-Q4_K_XL/'
    'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf')
SHARD2 = os.environ.get(
    'VEIN_TEST_SHARD2',
    '/mnt/ai_models/models/gufo-qwen4-q4kxl/UD-Q4_K_XL/'
    'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf')
DFLASH = os.environ.get(
    'VEIN_TEST_DFLASH',
    '/mnt/ai_models/models/gufo-qwen4-dflash2/'
    'Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf')


def free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def request(port, method, path, obj=None, timeout=300):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        body = None
        headers = {'Host': f'127.0.0.1:{port}'}
        if obj is not None:
            body = json.dumps(obj).encode()
            headers['Content-Type'] = 'application/json'
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        data = response.read()
        return response.status, data
    finally:
        conn.close()


def main():
    if not HOST or not os.path.isfile(HOST):
        raise SystemExit('usage: long_prefill_health.py HOST [RUNS]')
    port = free_port()
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = os.environ.get(
        'VEIN_TEST_LD_LIBRARY_PATH', os.path.dirname(HOST))
    log = open('/tmp/measure_long_server.log', 'w')
    proc = subprocess.Popen(
        [HOST, 'serve', SHARD1, SHARD2, str(port), 'qwen4', DFLASH, '-'],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        deadline = time.time() + 180
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f'server exited {proc.returncode}')
            try:
                st, _ = request(port, 'GET', '/health', timeout=2)
                if st == 200:
                    break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError('server not ready')

        for run in range(RUNS):
            prefix = (
                f'hillclimb-{time.time_ns()} ' +
                'The quick brown fox jumps over the lazy dog.\n' * 800)
            result = {}

            def worker():
                t0 = time.time()
                try:
                    st, data = request(port, 'POST', '/v1/completions', {
                        'prompt': prefix,
                        'max_tokens': 4,
                        'temperature': 0,
                        'cache_prompt': False,
                    })
                    result['status'] = st
                    result['total_s'] = round(time.time() - t0, 3)
                    if st == 200:
                        obj = json.loads(data)
                        result['prompt_n'] = obj['timings']['prompt_n']
                        result['prompt_ms'] = obj['timings']['prompt_ms']
                except Exception as exc:
                    result['error'] = f'{type(exc).__name__}: {exc}'

            thread = threading.Thread(target=worker)
            thread.start()
            time.sleep(0.1)
            latencies = []
            while thread.is_alive():
                t0 = time.time()
                try:
                    st, _ = request(port, 'GET', '/health', timeout=300)
                    if st != 200:
                        raise RuntimeError(f'health status {st}')
                    latencies.append(time.time() - t0)
                except Exception as exc:
                    result['health_error'] = f'{type(exc).__name__}: {exc}'
                    break
            thread.join()
            latencies.sort()
            result['health_samples'] = len(latencies)
            result['health_max_s'] = (
                round(latencies[-1], 3) if latencies else None)
            result['health_p50_s'] = (
                round(latencies[len(latencies) // 2], 3)
                if latencies else None)
            result['run'] = run
            print(json.dumps(result), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


if __name__ == '__main__':
    main()
