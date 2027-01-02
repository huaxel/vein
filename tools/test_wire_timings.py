#!/usr/bin/env python3
"""Unit tests for the pure parts of tools/wire_timings.py (no server needed)."""

import json
import unittest

import wire_timings


def good(**over):
    timings = {
        'cache_n': 4, 'prompt_n': 6, 'prompt_ms': 1.0,
        'prompt_per_second': 6000.0, 'predicted_n': 3, 'predicted_ms': 2.0,
        'predicted_per_second': 1500.0,
    }
    timings.update(over)
    return {'usage': {'prompt_tokens': 10, 'completion_tokens': 3},
            'timings': timings}


class CheckTimingsTest(unittest.TestCase):
    def test_accepts_a_consistent_object(self):
        self.assertEqual(wire_timings.check_timings(good())['prompt_n'], 6)

    def test_rejects_a_missing_field(self):
        obj = good()
        del obj['timings']['prompt_per_second']
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_timings(obj)
        self.assertIn('prompt_per_second', str(ctx.exception))

    def test_rejects_prompt_n_that_ignores_the_cached_prefix(self):
        # 10 prompt tokens with 4 cached means 6 evaluated, not 10.
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_timings(good(prompt_n=10))
        self.assertIn('cache_n', str(ctx.exception))

    def test_rejects_predicted_n_that_disagrees_with_usage(self):
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_timings(good(predicted_n=9))
        self.assertIn('completion_tokens', str(ctx.exception))

    def test_rejects_a_decode_phase_with_no_time(self):
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_timings(good(predicted_ms=0.0,
                                            predicted_per_second=0.0))
        self.assertIn('decode', str(ctx.exception))

    def test_rejects_a_prompt_phase_with_no_time(self):
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_timings(good(prompt_ms=0.0,
                                            prompt_per_second=0.0))
        self.assertIn('prompt', str(ctx.exception))

    def test_accepts_a_fully_cached_prompt_with_a_zero_rate(self):
        # A prefix hit evaluates nothing, so a rate would be a division by no
        # work. The counts still have to agree.
        obj = good(cache_n=10, prompt_n=0, prompt_ms=0.5,
                   prompt_per_second=0.0)
        self.assertEqual(wire_timings.check_timings(obj)['prompt_n'], 0)

    def test_rejects_a_cached_prompt_that_claims_a_rate(self):
        obj = good(cache_n=10, prompt_n=0, prompt_ms=0.5,
                   prompt_per_second=118.0)
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_timings(obj)
        self.assertIn('evaluated nothing', str(ctx.exception))

    def test_rejects_a_body_without_timings(self):
        with self.assertRaises(wire_timings.CheckFailed):
            wire_timings.check_timings({'usage': {'prompt_tokens': 1,
                                                  'completion_tokens': 1}})

    def test_accepts_a_chunk_without_usage(self):
        # llama.cpp's streamed chat final chunk carries timings and no usage,
        # so the cross-check must not be required.
        obj = {'timings': good()['timings']}
        self.assertEqual(wire_timings.check_timings(obj)['predicted_n'], 3)

    def test_skips_the_cross_check_when_usage_is_partial(self):
        obj = {'usage': {'prompt_tokens': 1}, 'timings': good()['timings']}
        self.assertEqual(wire_timings.check_timings(obj)['prompt_n'], 6)

    def test_rejects_a_count_that_is_not_a_token_count(self):
        for field, value in (('prompt_n', -1), ('predicted_n', '3'),
                             ('cache_n', 1.5)):
            with self.assertRaises(wire_timings.CheckFailed) as ctx:
                wire_timings.check_timings(good(**{field: value}))
            self.assertIn(field, str(ctx.exception))


def cold(prompt_n=6, cache_n=0, text='Paris'):
    timings = good(cache_n=cache_n, prompt_n=prompt_n,
                   prompt_ms=1.0, prompt_per_second=6000.0)['timings']
    return (timings, text)


class ColdSequenceTest(unittest.TestCase):
    def test_accepts_a_honoured_flag_with_a_warm_repeat(self):
        colds = [cold(), cold()]
        warms = [cold(prompt_n=0, cache_n=6), cold(prompt_n=0, cache_n=6)]
        self.assertEqual(wire_timings.check_cold_sequence(colds, warms), 6)

    def test_rejects_a_second_cold_run_that_reused_a_prefix(self):
        # This is the bug the check exists for: the flag is ignored.
        colds = [cold(), cold(prompt_n=0, cache_n=6)]
        warms = [cold(prompt_n=0, cache_n=6), cold(prompt_n=0, cache_n=6)]
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_cold_sequence(colds, warms)
        self.assertIn('cold run 2 reused', str(ctx.exception))

    def test_rejects_cold_runs_that_evaluated_different_counts(self):
        colds = [cold(), cold(prompt_n=4)]
        warms = [cold(prompt_n=0, cache_n=6), cold(prompt_n=0, cache_n=6)]
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_cold_sequence(colds, warms)
        self.assertIn('different counts', str(ctx.exception))

    def test_rejects_a_server_that_never_reuses_a_prefix(self):
        # Without a prefix cache the check cannot tell a cold run from a warm one.
        colds = [cold(), cold()]
        warms = [cold(prompt_n=6), cold(prompt_n=6)]
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_cold_sequence(colds, warms)
        self.assertIn('no prompt cache', str(ctx.exception))

    def test_rejects_text_that_changes_between_runs(self):
        colds = [cold(), cold(text='Lyon')]
        warms = [cold(prompt_n=0, cache_n=6), cold(prompt_n=0, cache_n=6)]
        with self.assertRaises(wire_timings.CheckFailed) as ctx:
            wire_timings.check_cold_sequence(colds, warms)
        self.assertIn('different text', str(ctx.exception))


class FinalFrameTest(unittest.TestCase):
    def test_finds_the_chunk_with_a_finish_reason(self):
        delta = {'choices': [{'delta': {'content': 'hi'},
                              'finish_reason': None}]}
        final = {'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                 'usage': {'prompt_tokens': 1, 'completion_tokens': 1}}
        body = ('data: %s\n\ndata: %s\n\ndata: [DONE]\n\n'
                % (json.dumps(delta), json.dumps(final))).encode()
        self.assertEqual(wire_timings.final_frame(body, True), final)

    def test_raises_when_the_stream_never_finishes(self):
        body = b'data: {"choices":[{"delta":{},"finish_reason":null}]}\n\n'
        with self.assertRaises(wire_timings.CheckFailed):
            wire_timings.final_frame(body, True)

    def test_reads_a_plain_json_body(self):
        obj = {'choices': [{'finish_reason': 'stop'}], 'timings': {}}
        self.assertEqual(wire_timings.final_frame(json.dumps(obj).encode(),
                                                  False), obj)


if __name__ == '__main__':
    unittest.main()
