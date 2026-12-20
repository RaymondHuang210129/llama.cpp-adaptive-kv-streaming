import hashlib
from contextlib import contextmanager
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch
from typing import Any

SPEC = importlib.util.spec_from_file_location('swe_sweep', Path(__file__).parents[1] / 'run-swe-context-sweep.py')
assert SPEC is not None and SPEC.loader is not None
SWEEP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SWEEP)


class SweepTests(unittest.TestCase):
    def args(self, *extra):
        return SWEEP.arguments(['--server', 'llama-server', '--model', 'target.gguf',
                                '--model-draft', 'draft.gguf', '--recurrent-rollback', 'compact', *extra])

    def test_checkpoint_limit_is_explicit_in_measurement_and_fitter_commands(self):
        default = self.args('--modes', 'target')
        self.assertNotIn('ctx_checkpoints', SWEEP.identity_arguments(default))
        self.assertNotIn('--ctx-checkpoints', SWEEP.server_command(default, 'target', 4, 1024, 1249))
        for count in (0, 8, 32):
            with tempfile.TemporaryDirectory() as temporary:
                args = self.args('--modes', 'target', '--slots', '4', '--ctx-checkpoints', str(count),
                                 '--output', temporary)
                command = SWEEP.server_command(args, 'target', 4, 1024, 1249)
                self.assertIn('--ctx-checkpoints', command)
                self.assertEqual(command[command.index('--ctx-checkpoints') + 1], str(count))
                self.assertEqual(SWEEP.identity_arguments(args)['ctx_checkpoints'], count)

                def fit(config):
                    self.assertEqual(config.ctx_checkpoints, count)
                    SWEEP.write_json(config.output / 'result.json', {'arena_mib': 2308, 'next_mib_rejected': 2309,
                                                                     'context_size': args.context_size, 'context_semantics': {'slots': 4}, 'spec_mode': 'none',
                                                                     'max_observed_text_decode_selection': 4, 'startup_warmup': False, 'ctx_checkpoints': count})
                with patch.object(SWEEP.finder(), 'fit', side_effect=fit):
                    self.assertEqual(SWEEP.fit_arena(args, 'target', 4), 2292)
        for count in (-1, 2**31):
            with self.assertRaises(SystemExit):
                self.args('--ctx-checkpoints', str(count))

    def test_default_grid_reproduces_the_published_experiment(self):
        self.assertEqual(self.args().arena_reserve_mib, 16)
        plan = SWEEP.make_plan(self.args())
        self.assertEqual(len(plan['cases']), 98)
        self.assertEqual(len(plan['points']), 66)
        self.assertEqual({n: sum(case['slots'] == n for case in plan['cases']) for n in range(1, 5)},
                         {1: 64, 2: 16, 3: 10, 4: 8})
        self.assertEqual(sum(case['slots'] for case in plan['cases']), 158)
        cases = {case['id']: case for case in plan['cases']}
        for case in cases.values():
            self.assertLessEqual(case['slots'] * (case['history_tokens'] + 528), 262144)
        endpoints = {n: max(case['history_tokens'] for case in cases.values() if case['slots'] == n) for n in range(1, 5)}
        self.assertEqual(endpoints, {1: 261616, 2: 130544, 3: 81920, 4: 65008})
        self.assertEqual([case['labels'] for case in plan['cases'][:3]], [['A'], ['B'], ['A', 'B']])

    def test_fitted_maximum_is_reserved_once_and_fixed_arenas_remain_explicit(self):
        for reserve in (0, 16):
            with self.subTest(reserve=reserve), tempfile.TemporaryDirectory() as temporary:
                args = self.args('--modes', 'target', '--slots', '1', '--output', temporary,
                                 '--arena-reserve-mib', str(reserve))
                module = SWEEP.finder()

                def fit(config):
                    self.assertEqual(config.arena_reserve_mib, 0)
                    SWEEP.write_json(config.output / 'result.json', {
                        'arena_mib': 2308, 'next_mib_rejected': 2309, 'context_size': args.context_size,
                        'context_semantics': {'slots': 1}, 'spec_mode': 'none', 'startup_warmup': False})

                with patch.object(module, 'fit', side_effect=fit):
                    self.assertEqual(SWEEP.fit_arena(args, 'target', 1), 2308 - reserve)
                    self.assertEqual(SWEEP.fit_arena(args, 'target', 1), 2308 - reserve)
                selected = json.loads((args.output / 'fits/target-n1/selected-arena.json').read_text())
                self.assertEqual(selected, {'maximum_arena_mib': 2308, 'reserve_mib': reserve,
                                            'arena_mib': 2308 - reserve})
        args = self.args('--arena-mib', '2292')
        with patch.object(SWEEP, 'finder', side_effect=AssertionError('fixed arena must not fit')):
            self.assertEqual(SWEEP.fit_arena(args, 'target', 1), 2292)

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'install benchmarks/requirements-swe-sweep.txt')
    def test_tracked_checkout_runs_without_local_experiment_helpers(self):
        source = Path(__file__).resolve().parents[2]
        tracked = subprocess.run(['git', 'ls-files', '-z', '--', 'benchmarks', 'gguf-py/gguf'],
                                 cwd=source, check=True, capture_output=True).stdout.decode().split('\0')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkout = root / 'checkout'
            for name in filter(None, tracked):
                target = checkout / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, target)
            entry = checkout / 'benchmarks/run-swe-context-sweep.py'
            command = [sys.executable, '-I', str(entry), '--server', 'server', '--model', 'target.gguf',
                       '--model-draft', 'draft.gguf', '--modes', *SWEEP.MODES,
                       '--recurrent-rollback', 'compact', '--reuse-prefill', '--output', str(root / 'results')]
            result = subprocess.run([*command, '--plan-only'], cwd=root, check=True, capture_output=True, text=True)
            plan = json.loads(result.stdout)
            self.assertEqual(len(plan['cases']), 392)
            self.assertEqual(len(plan['points']), 264)
            probe = textwrap.dedent('''\
                import importlib.util
                from pathlib import Path
                import sys
                spec = importlib.util.spec_from_file_location('swe_checkout', sys.argv[1])
                sweep = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(sweep)
                args = sweep.arguments(sys.argv[2:])
                args.output.mkdir()
                assert sweep.finder().ROOT == Path(sys.argv[1]).resolve().parents[1]
                assert (sweep.finder().ROOT / 'benchmarks/data/online-articles-262144-words.txt').is_file()
                plan = sweep.make_plan(args)
                records = [{'score': {'case': case, 'decode_tps': 10 * case['slots'],
                                      'draft_generated': 0, 'draft_accepted': 0}} for case in plan['cases']]
                arenas = {mode: {str(n): 1000 for n in args.slots} for mode in args.modes}
                points = sweep.plot_results(args, plan, records, arenas)
                assert len(points) == 264
                for mode in args.modes:
                    for extension in ('png', 'svg'):
                        assert (args.output / (mode + '-slots.' + extension)).stat().st_size > 1000
                        if args.cohort_references:
                            for view in ('aggregate', 'per-request'):
                                assert (args.output / (mode + '-cohort-' + view + '-context.' + extension)).stat().st_size > 1000
                assert (args.output / 'plot-data.csv').is_file()
            ''')
            result = subprocess.run([sys.executable, '-I', '-c', probe, str(entry), *command[3:]],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            expanded = subprocess.run([*command, '--cohort-references', '--plan-only'], cwd=root,
                                      check=True, capture_output=True, text=True)
            expanded_plan = json.loads(expanded.stdout)
            ids = {case['id'] for case in expanded_plan['cases']}
            self.assertTrue(all(key in ids for point in expanded_plan['points']
                                for key in point['serial'] + point['aggregate_serial']))
            cohort_arguments = [*command[3:], '--cohort-references']
            cohort_arguments[cohort_arguments.index('--output') + 1] = str(root / 'cohort-results')
            result = subprocess.run([sys.executable, '-I', '-c', probe, str(entry), *cohort_arguments],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_context_modes_and_slot_capacity_are_configurable(self):
        args = self.args('--modes', 'target', 'mtp', 'dflash', '--context-size', '65536')
        plan = SWEEP.make_plan(args)
        self.assertEqual(len(plan['cases']), 72)
        self.assertEqual(len(plan['points']), 48)
        self.assertEqual({case['mode'] for case in plan['cases']}, {'target', 'mtp', 'dflash'})
        self.assertEqual(SWEEP.make_plan(self.args('--slots', '2', '--max-history', '16384'))['points'][0]['slots'], 2)
        odd = SWEEP.make_plan(self.args('--slots', '1', '--context-step', '1000', '--max-history', '3000'))
        self.assertEqual(len({case['id'] for case in odd['cases']}), 6)

    def test_selected_and_configured_slots_are_independent(self):
        args = self.args('--modes', 'target', '--slots', '1', '--configured-slots', '4', '--max-history', '8192')
        plan = SWEEP.make_plan(args)
        self.assertTrue(all(case['slots'] == 1 for case in plan['cases']))
        command = SWEEP.server_command(args, 'target', 1, 1024, 1249)
        self.assertEqual(command[command.index('--parallel') + 1], '4')
        self.assertIn('--kv-unified', command)
        self.assertEqual(SWEEP.identity_arguments(args)['configured_slots'], 4)
        self.assertNotIn('configured_slots', SWEEP.identity_arguments(self.args()))
        with self.assertRaises(SystemExit):
            self.args('--slots', '3', '--configured-slots', '2')

    def test_parity_fit_probes_the_selected_count_in_the_configured_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '1', '--configured-slots', '4', '--output', temporary)
            module = SWEEP.finder()

            def fit(config):
                self.assertEqual(config.parallel, 4)
                self.assertEqual(config.probe_selected, 1)
                SWEEP.write_json(config.output / 'result.json', {'arena_mib': 2308, 'next_mib_rejected': 2309,
                                                                 'context_size': args.context_size, 'context_semantics': {'slots': 4}, 'max_observed_text_decode_selection': 1,
                                                                 'spec_mode': 'none', 'startup_warmup': False})
            with patch.object(module, 'fit', side_effect=fit):
                self.assertEqual(SWEEP.fit_arena(args, 'target', 1), 2292)

    def test_single_selected_sample_keeps_the_real_configured_capacity(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '1', '--configured-slots', '4',
                             '--max-history', '8192', '--output', temporary)
            case = SWEEP.make_plan(args)['cases'][0]

            @contextmanager
            def server(runtime, command, folder):
                self.assertEqual(command[command.index('--parallel') + 1], '4')
                (folder / 'server.log').write_text('stream group bind: selected=1 rows=1 phase=decode\nstop processing:\n')
                yield 'http://local'
            rows = [{'id_slot': 0, 'tokens': list(range(512)), 'token_times': list(range(512)),
                     'timings': {'predicted_n': 512, 'prompt_n': 8192, 'cache_n': 0},
                     'generation_settings': {'speculative.types': 'none'}}]
            props = {'total_slots': 4, 'stream_context_limits': {'selected_group': args.context_size}}
            with patch.object(SWEEP, 'server_process', side_effect=server), \
                    patch.object(SWEEP, 'request_json', return_value=props), \
                    patch.object(SWEEP, 'stream_completions', return_value=rows):
                result = SWEEP.run_case(args, case, {'A': list(range(8192))}, 1024, {'test': 'configured-four'})
            self.assertEqual(result['score']['case']['slots'], 1)
            self.assertEqual(result['score']['decode_tps'], 1)
            with self.assertRaisesRegex(ValueError, 'subset|selection'):
                SWEEP.score_case(args, case, rows, 'stream group bind: selected=2 rows=2 phase=decode\nstop processing:\n')

    def test_cohort_references_include_every_matching_serial_workload(self):
        args = self.args('--modes', 'target', '--slots', '3', '4', '--max-history', '16384',
                         '--cohort-references', '--reuse-prefill')
        plan = SWEEP.make_plan(args)
        cases = {case['id']: case for case in plan['cases']}
        for point in plan['points']:
            for field, history in [('serial', point['history_tokens']),
                                   ('aggregate_serial', point['slots'] * point['history_tokens'])]:
                refs = [cases[key] for key in point[field]]
                self.assertEqual([case['labels'][0] for case in refs], list('ABCD'[:point['slots']]))
                self.assertTrue(all(case['slots'] == 1 and case['history_tokens'] == history for case in refs))
        self.assertEqual({case['slots'] for case in cases.values()}, {1, 3, 4})
        for label in 'ABCD':
            histories = [case['history_tokens'] for case in plan['cases'] if case['labels'] == [label]]
            self.assertEqual(histories, sorted(set(histories)))

    def test_shared_target_serial_reference_preserves_draft_cohorts_and_samples(self):
        options = ['--modes', 'target', 'mtp', '--slots', '1', '3', '4', '--max-history', '16384',
                   '--cohort-references', '--reuse-prefill']
        original = self.args(*options)
        shared = self.args(*options, '--target-serial-reference', 'ab')
        before, after = SWEEP.make_plan(original), SWEEP.make_plan(shared)
        old_cases = {case['id']: case for case in before['cases']}
        for case in after['cases']:
            self.assertEqual(case, old_cases[case['id']])
            if case['mode'] == 'target' and case['slots'] == 1:
                self.assertIn(case['labels'], [['A'], ['B']])
        self.assertEqual([case for case in before['cases'] if case['mode'] == 'mtp'],
                         [case for case in after['cases'] if case['mode'] == 'mtp'])
        for point in after['points']:
            if point['mode'] == 'target':
                for key in ('serial', 'aggregate_serial'):
                    self.assertEqual([old_cases[ref]['labels'][0] for ref in point[key]], ['A', 'B'])
        self.assertEqual(SWEEP.identity_arguments(original), SWEEP.identity_arguments(shared))
        self.assertEqual(after['target_serial_reference'], 'ab')
        with self.assertRaises(SystemExit):
            self.args('--target-serial-reference', 'ab')

    def test_shared_target_reference_figures_identify_the_actual_serial_datasets(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '4', '--max-history', '8192',
                             '--cohort-references', '--target-serial-reference', 'ab', '--output', temporary)
            plan = SWEEP.make_plan(args)
            records = [{'score': {'case': case, 'decode_tps': 20, 'draft_generated': 0,
                                  'draft_accepted': 0}} for case in plan['cases']]
            comparison, = SWEEP.cohort_comparisons(plan, records)
            self.assertEqual(len(comparison['serial_per_request_cases']), 2)
            self.assertEqual(comparison['serial_reference'], 'shared A/B mean')
            self.assertEqual(comparison['measured_cases'], ['target-h8192-ABCD'])
            SWEEP.plot_results(args, plan, records, {'target': {'1': 1024, '4': 1024}})
            for view in ('aggregate', 'per-request'):
                text = (args.output / f'target-cohort-{view}-context.svg').read_text()
                self.assertIn('Serial A+B mean (shared reference)', text)
                self.assertNotIn('Serial A+B+C+D mean', text)

    def test_cohort_endpoints_use_the_shortest_natural_bank_without_padding(self):
        args = self.args('--modes', 'target', '--context-size', '65536', '--cohort-references')
        banks = {label: [0] * length for label, length in zip('ABCD', [90000, 80000, 70000, 52000])}
        plan = SWEEP.make_plan(args, banks)
        SWEEP.validate_banks(plan, banks)
        self.assertEqual(plan['natural_history_limit'], 52000)
        for case in plan['cases']:
            self.assertLessEqual(case['slots'] * case['history_tokens'], 52000)
            self.assertLessEqual(case['slots'] * (case['history_tokens'] + 528), args.context_size)
        self.assertEqual(max(p['history_tokens'] for p in plan['points'] if p['slots'] == 4), 13000)
        only_two = SWEEP.make_plan(self.args('--modes', 'target', '--slots', '2', '--cohort-references'), banks)
        self.assertEqual(only_two['natural_history_limit'], 80000)

    def test_cohort_comparison_uses_matching_means_and_never_invents_missing_runs(self):
        args = self.args('--modes', 'target', '--slots', '4', '--max-history', '8192', '--cohort-references')
        plan = SWEEP.make_plan(args)
        point = plan['points'][0]
        records: list[dict[str, Any]] = [{'score': {'case': case, 'decode_tps': case['history_tokens'] / 8192 + 'ABCD'.index(case['labels'][0]),
                                                    'draft_generated': 0, 'draft_accepted': 0}} for case in plan['cases']]
        comparison, = SWEEP.cohort_comparisons(plan, records)
        self.assertEqual(comparison['serial_per_request_tps'], 2.5)
        self.assertEqual(comparison['serial_aggregate_tps'], 5.5)
        self.assertEqual(comparison['aggregate_context_tokens'], 32768)
        without_d = [record for record in records if record['score']['case']['id'] != point['aggregate_serial'][-1]]
        self.assertEqual(SWEEP.cohort_comparisons(plan, without_d), [])
        self.assertEqual(len({p['history_tokens'] for p in SWEEP.make_plan(
            self.args('--modes', 'target', '--slots', '1', '--cohort-references'),
            {'A': [0] * 17000, 'B': [0] * 17000})['points']}), 3)

    def test_cohort_acceptance_uses_draft_counts_and_aligned_contexts(self):
        args = self.args('--modes', 'mtp', '--slots', '4', '--max-history', '8192', '--cohort-references')
        plan = SWEEP.make_plan(args)
        records = []
        for case in plan['cases']:
            label = 'ABCD'.index(case['labels'][0])
            generated = 100 if case['slots'] == 4 else 10 * (label + 1)
            accepted = 75 if case['slots'] == 4 else [1, 2, 3, 20][label]
            records.append({'score': {'case': case, 'decode_tps': 20, 'draft_generated': generated,
                                      'draft_accepted': accepted}})
        comparison, = SWEEP.cohort_comparisons(plan, records)
        self.assertEqual(comparison['draft_acceptance'], .75)
        self.assertEqual(comparison['serial_per_request_draft_acceptance'], .26)
        self.assertEqual(comparison['serial_aggregate_draft_acceptance'], .26)
        with tempfile.TemporaryDirectory() as temporary:
            args.output = Path(temporary)
            SWEEP.plot_results(args, plan, records, {'mtp': {'1': 1024, '4': 1024}})
            for view in ('aggregate', 'per-request'):
                svg = args.output / f'mtp-cohort-{view}-context.svg'
                self.assertGreater(svg.stat().st_size, 1000)
                text = svg.read_text()
                self.assertIn('Draft acceptance', text)
                self.assertIn('Serial A+B+C+D mean', text)

    def test_mode_commands_do_not_mix_draft_models_or_k4v(self):
        args = self.args('--mtp-model-draft', 'assistant.gguf', '--cache-type-k', 'q4_0', '--cache-type-v', 'q4_0')
        for mode, expected, draft, length in [('target', 'none', None, None), ('mtp', 'draft-mtp', 'assistant.gguf', '3'),
                                              ('dflash', 'draft-dflash', 'draft.gguf', '7'), ('dflash-k4v', 'ngram-map-k4v,draft-dflash', 'draft.gguf', '7')]:
            with self.subTest(mode=mode):
                command = SWEEP.server_command(args, mode, 3, 1234, 1249)
                self.assertEqual(command[command.index('--spec-type') + 1], expected)
                self.assertIn('--kv-unified', command)
                self.assertIn('--no-warmup', command)
                self.assertEqual('--model-draft' in command, draft is not None)
                if draft:
                    self.assertEqual(command[command.index('--model-draft') + 1], draft)
                    self.assertEqual(command[command.index('--spec-draft-n-max') + 1], length)
                self.assertEqual('--spec-ngram-map-k4v-size-n' in command, mode == 'dflash-k4v')
                self.assertEqual(command[command.index('--cache-type-k') + 1], 'q4_0')

    def test_invalid_or_ambiguous_configuration_fails_before_execution(self):
        for extra in [('--slots', '5'), ('--slots', '2', '2'), ('--context-step', '0'),
                      ('--decode-tokens', '32'), ('--mtp-length', '7'), ('--modes', 'target', 'target')]:
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.args(*extra)
        with self.assertRaises(SystemExit):
            SWEEP.arguments(['--server', 's', '--model', 'm', '--modes', 'mtp'])

    def test_fixed_histories_have_distinct_pinned_identities(self):
        self.assertEqual([row['label'] for row in SWEEP.HISTORIES], list('ABCD'))
        self.assertEqual([row['row'] for row in SWEEP.HISTORIES], [351, 1289, 628, 876])
        self.assertEqual([row['assistant'] for row in SWEEP.HISTORIES], [439, 458, 397, 340])
        self.assertEqual(len({row['instance_id'] for row in SWEEP.HISTORIES}), 4)
        self.assertEqual(len(SWEEP.SHARDS), 2)
        self.assertIn('4fa4c2ae9afc6b397bc50391d43450c79993c138', SWEEP.DATASET_REVISION)

    def test_missing_curve_grid_is_rejected_before_download(self):
        with self.assertRaisesRegex(ValueError, 'context points'):
            SWEEP.make_plan(self.args('--context-size', '8192'))

    def test_log_follower_needs_no_models_and_switches_attempts(self):
        args = SWEEP.arguments(['--follow-logs'])
        self.assertIsNone(args.model)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / 'cases/old/attempt-1/server.log'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'hide\ninitial\n')
            new = root / 'cases/new/attempt-1/server.log'
            output = io.BytesIO()
            step = 0

            def advance(_):
                nonlocal step
                step += 1
                if step == 1:
                    with old.open('ab') as handle:
                        handle.write(b'old final\n')
                    new.parent.mkdir(parents=True)
                    new.write_bytes(b'new initial\n')
                    os.utime(old, ns=(1_000_000_000, 1_000_000_000))
                    os.utime(new, ns=(2_000_000_000, 2_000_000_000))
                elif step == 2:
                    with new.open('ab') as handle:
                        handle.write(b'new final\n')
                else:
                    raise KeyboardInterrupt

            with patch.object(SWEEP.sys, 'stdout') as stdout, patch.object(SWEEP.time, 'sleep', side_effect=advance):
                stdout.buffer = output
                SWEEP.follow_logs(root, 1)
            self.assertNotIn(b'hide\n', output.getvalue())
            for text in (b'initial\n', b'old final\n', b'new initial\n', b'new final\n'):
                self.assertIn(text, output.getvalue())

    def test_prefix_excludes_the_selected_reply_and_keeps_historical_tools(self):
        row = {'messages': [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'question'},
                            {'role': 'assistant', 'content': 'historical', 'tool_calls': [{'id': 'c1', 'type': 'function',
                                                                                           'function': {'name': 'read', 'arguments': '{"path":"file"}'}}]},
                            {'role': 'tool', 'content': 'past result', 'tool_call_id': 'c1'},
                            {'role': 'assistant', 'content': 'FUTURE MUST NOT LEAK'}, {'role': 'user', 'content': 'later'}],
               'tools': [json.dumps({'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object'}}})]}
        before = json.dumps(row)
        result = SWEEP.make_prefix(row, 4)
        self.assertEqual(len(result['messages']), 4)
        self.assertNotIn('FUTURE', json.dumps(result))
        self.assertEqual(result['tools'][0]['function']['name'], 'read')
        self.assertEqual(json.dumps(row), before)
        with self.assertRaises(ValueError):
            SWEEP.make_prefix(row, 3)

    def test_download_is_pinned_verified_and_cached(self):
        content = b'parquet fixture'
        shard = {'path': 'data/test.parquet', 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            with patch.object(SWEEP.urllib.request, 'urlopen', return_value=io.BytesIO(content)) as request:
                path = SWEEP.download_shard('fixture', shard, cache)
                self.assertIn(SWEEP.DATASET_REVISION, request.call_args.args[0].full_url)
            with patch.object(SWEEP.urllib.request, 'urlopen', side_effect=AssertionError('cached file downloaded again')):
                self.assertEqual(SWEEP.download_shard('fixture', shard, cache), path)
            path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'hash|checksum'):
                SWEEP.download_shard('fixture', shard, cache)

    def test_insufficient_natural_history_is_not_padded(self):
        plan = SWEEP.make_plan(self.args('--max-history', '8192'))
        banks = {label: list(range(8192)) for label in 'ABCD'}
        SWEEP.validate_banks(plan, banks)
        banks['D'].pop()
        with self.assertRaisesRegex(ValueError, 'D|history'):
            SWEEP.validate_banks(plan, banks)

    def test_resume_rejects_a_changed_identity_or_modified_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            raw = folder / 'streams.json'
            raw.write_text('[]')
            record = {'identity': {'model': 'a'}, 'streams_sha256': SWEEP.digest(raw), 'score': 1}
            SWEEP.write_json(folder / 'complete.json', record)
            self.assertEqual(SWEEP.completed_case(folder, {'model': 'a'}), record)
            with self.assertRaisesRegex(ValueError, 'identity|configuration'):
                SWEEP.completed_case(folder, {'model': 'b'})
            raw.write_text('[1]')
            with self.assertRaisesRegex(ValueError, 'hash|modified'):
                SWEEP.completed_case(folder, {'model': 'a'})

    def test_completed_raw_response_is_recovered_without_another_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '1', '--max-history', '8192', '--output', temporary)
            case = SWEEP.make_plan(args)['cases'][0]
            directory = args.output / 'cases' / case['id']
            folder = directory / 'attempt-1'
            folder.mkdir(parents=True)
            (folder / 'server.log').write_text('finished\n')
            rows = [{'id_slot': 0, 'tokens': list(range(512)), 'token_times': list(range(512)),
                     'timings': {'predicted_n': 512, 'prompt_n': 8192, 'cache_n': 0},
                     'generation_settings': {'speculative.types': 'none'}}]
            SWEEP.write_json(directory / 'streams.json', rows)
            SWEEP.write_json(directory / 'streams-receipt.json', {'identity': {'same': True},
                                                                  'streams_sha256': SWEEP.digest(directory / 'streams.json'), 'artifact_directory': str(folder)})
            with patch.object(SWEEP, 'server_process', side_effect=AssertionError('valid sample was rerun')):
                record = SWEEP.run_case(args, case, {}, 1024, {'same': True})
            self.assertEqual(record['score']['decode_tps'], 1)
            self.assertTrue((directory / 'complete.json').exists())

    def test_smaller_decode_subset_is_never_published_as_two_slot_speed(self):
        args = self.args('--modes', 'target', '--slots', '2', '--max-history', '8192')
        case = SWEEP.make_plan(args)['cases'][0]
        rows: list[dict[str, Any]] = [{'id_slot': slot, 'tokens': list(range(512)), 'token_times': list(range(512)),
                                       'timings': {'predicted_n': 512, 'prompt_n': 8192, 'cache_n': 0},
                                       'generation_settings': {'speculative.types': 'none'}} for slot in range(2)]
        correct = 'stream group bind: selected=2 rows=2 phase=decode\nstop processing: n_tokens=8703\n'
        self.assertEqual(SWEEP.score_case(args, case, rows, correct)['decode_tps'], 2)
        with self.assertRaisesRegex(ValueError, 'subset'):
            SWEEP.score_case(args, case, rows, correct.replace('selected=2', 'selected=1'))
        rows[0]['generation_settings']['speculative.types'] = 'draft-dflash'
        with self.assertRaisesRegex(ValueError, 'mode'):
            SWEEP.score_case(args, case, rows, correct)


if __name__ == '__main__':
    unittest.main()
