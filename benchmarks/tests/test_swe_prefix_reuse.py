import copy
import importlib.util
from contextlib import contextmanager
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from typing import Any

SPEC = importlib.util.spec_from_file_location('swe_prefix', Path(__file__).parents[1] / 'run-swe-context-sweep.py')
assert SPEC is not None and SPEC.loader is not None
SWEEP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SWEEP)


class PrefixTests(unittest.TestCase):
    def args(self, *extra):
        return SWEEP.arguments(['--server', 'server', '--model', 'model.gguf', '--model-draft', 'draft.gguf',
                                '--recurrent-rollback', 'compact', '--reuse-prefill', *extra])

    def test_prefix_grid_groups_one_server_per_mode_and_count_and_grows_each_history(self):
        args = self.args('--modes', 'target', 'mtp')
        plan = SWEEP.make_plan(args)
        self.assertEqual(len(plan['cases']), 196)
        groups = SWEEP.case_groups(plan)
        self.assertEqual(len(groups), 8)
        for group in groups:
            self.assertEqual(len({(c['mode'], c['slots']) for c in group}), 1)
            cohorts = {}
            for case in group:
                cohorts.setdefault(tuple(case['labels']), []).append(case['history_tokens'])
            for histories in cohorts.values():
                self.assertEqual(histories, sorted(histories))
        single = next(g for g in groups if g[0]['mode'] == 'target' and g[0]['slots'] == 1)
        self.assertEqual([c['labels'] for c in single[:32]], [['A']] * 32)
        self.assertEqual([c['labels'] for c in single[32:]], [['B']] * 32)

    def test_legacy_identity_does_not_gain_new_optional_default_fields(self):
        args = SWEEP.arguments(['--server', 's', '--model', 'm', '--modes', 'target'])
        values = SWEEP.identity_arguments(args)
        self.assertNotIn('reuse_prefill', values)
        self.assertNotIn('arena_fits_from', values)
        self.assertTrue(SWEEP.identity_arguments(self.args())['reuse_prefill'])

    def test_checkpoint_limit_changes_prefix_fit_fingerprint(self):
        default = self.args('--modes', 'target')
        explicit = self.args('--modes', 'target', '--ctx-checkpoints', '8')
        for args in (default, explicit):
            args._run_identity = dict(runtime={}, models={}, hardware={}, backend_environment={})
            args._fit_inputs = {}
        self.assertNotEqual(SWEEP.prefix_fit_fingerprint(default, 'target', 4),
                            SWEEP.prefix_fit_fingerprint(explicit, 'target', 4))

    def test_reused_fit_rejects_a_different_checkpoint_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.args('--modes', 'target', '--slots', '4', '--ctx-checkpoints', '8',
                             '--arena-fits-from', str(root))
            prior = {'arguments': SWEEP.identity_arguments(args), 'runtime': {}, 'hardware': {},
                     'backend_environment': {}, 'models': {'target': {}}}
            args._run_identity = copy.deepcopy(prior)
            prior['arguments']['ctx_checkpoints'] = 32
            SWEEP.write_json(root / 'identity.json', prior)
            SWEEP.write_json(root / 'fits/target-n4/result.json', {})
            with self.assertRaisesRegex(ValueError, 'checkpoint|configuration'):
                SWEEP.reused_fit(args, 'target', 4)

    def test_cached_fit_report_must_match_the_requested_checkpoint_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '4', '--ctx-checkpoints', '8', '--output', temporary)
            SWEEP.write_json(args.output / 'fits/target-n4/result.json', {'arena_mib': 1234,
                                                                          'next_mib_rejected': 1235, 'context_size': 262144, 'context_semantics': {'slots': 4},
                                                                          'spec_mode': 'none', 'startup_warmup': False, 'ctx_checkpoints': 32,
                                                                          'max_observed_text_decode_selection': 4})
            with patch.object(SWEEP, 'qualify_prefix_arena', return_value={'arena_mib': 1234}), \
                    self.assertRaisesRegex(ValueError, 'checkpoint|incompatible'):
                SWEEP.fit_arena(args, 'target', 4)

    def test_atomic_admission_has_a_distinct_protocol_and_fit_identity(self):
        legacy = self.args()
        atomic = self.args('--cohort-admission', 'atomic')
        self.assertNotIn('cohort_admission', SWEEP.identity_arguments(legacy))
        self.assertEqual(SWEEP.identity_arguments(atomic)['cohort_admission'], 'atomic')
        self.assertEqual(SWEEP.measurement_protocol(legacy), 'oceanus-swe-prefix-v2')
        self.assertEqual(SWEEP.measurement_protocol(atomic), 'oceanus-swe-prefix-atomic-v3')
        for args in (legacy, atomic):
            args._run_identity = dict(runtime={}, models={}, hardware={}, backend_environment={})
            args._fit_inputs = {}
        self.assertNotEqual(SWEEP.prefix_fit_fingerprint(legacy, 'target', 4),
                            SWEEP.prefix_fit_fingerprint(atomic, 'target', 4))

    def test_atomic_admission_submits_one_vector_and_preserves_logical_order(self):
        args = self.args('--cohort-admission', 'atomic')
        prompts = [[11, 12], [21, 22]]
        rows = [{'id_slot': slot, 'tokens': [slot, slot], 'token_times': [1, 2]} for slot in (3, 1)]
        with patch.object(SWEEP, 'stream_completions', return_value=rows) as submit, \
                patch.object(SWEEP, 'stream_pinned_cohort', side_effect=AssertionError('asynchronous admission')):
            actual = SWEEP.stream_prefix_cohort(args, 'http://local/completion', prompts,
                                                {'cache_prompt': True, 'n_predict': 512}, 10)
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(submit.call_args.args, ('http://local/completion',
                                                 {'cache_prompt': True, 'n_predict': 512, 'prompt': prompts}, 2, 10))
        self.assertEqual([row['id_slot'] for row in actual], [3, 1])
        self.assertEqual([row['prompt_tokens_sha256'] for row in actual],
                         [SWEEP.hashlib.sha256(SWEEP.canonical(prompt)).hexdigest() for prompt in prompts])
        legacy = self.args()
        with patch.object(SWEEP, 'stream_pinned_cohort', return_value=rows) as pinned:
            self.assertIs(SWEEP.stream_prefix_cohort(legacy, 'url', prompts, {}, 10), rows)
            pinned.assert_called_once_with('url', prompts, {}, 10)

    def test_atomic_scoring_accepts_sparse_slots_but_rejects_duplicates_and_foreign_ids(self):
        args = self.args('--modes', 'target', '--slots', '2', '--configured-slots', '4',
                         '--max-history', '8192', '--cohort-admission', 'atomic')
        case = SWEEP.make_plan(args)['cases'][0]
        rows = [{'id_slot': slot, 'tokens': list(range(512)), 'token_times': list(range(512)),
                 'timings': {'predicted_n': 512, 'prompt_n': 8192, 'cache_n': 0},
                 'generation_settings': {'speculative.types': 'none'}} for slot in (3, 1)]
        log = ('stream group bind: selected=2 rows=256 phase=prefill\n'
               'stream group bind: selected=2 rows=2 phase=decode\nstop processing:\n')
        self.assertEqual(SWEEP.score_case(args, case, rows, log)['decode_tps'], 2)
        for slots in ((1, 1), (1, 4), (-1, 1), (True, 3)):
            with self.subTest(slots=slots):
                for row, slot in zip(rows, slots):
                    row['id_slot'] = slot
                with self.assertRaisesRegex(ValueError, 'distinct|slots'):
                    SWEEP.score_case(args, case, rows, log)

    def test_atomic_scoring_rejects_late_prefill_admission(self):
        args = self.args('--modes', 'target', '--slots', '2', '--max-history', '8192',
                         '--cohort-admission', 'atomic')
        case = SWEEP.make_plan(args)['cases'][0]
        rows = [{'id_slot': slot} for slot in (1, 0)]
        for log in ('', 'stream group bind: selected=1 rows=256 phase=prefill\n',
                    'stream group bind: selected=2 rows=256 phase=prefill\nstream prefill join:'):
            with self.subTest(log=log), self.assertRaisesRegex(ValueError, 'prefill cohort'):
                SWEEP.score_case(args, case, rows, log)
        with self.assertRaises(SystemExit):
            SWEEP.arguments(['--server', 's', '--model', 'm', '--modes', 'target',
                             '--cohort-admission', 'atomic'])

    def test_atomic_prefix_retains_slot_mapping_and_preserves_failed_raw_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '2', '--configured-slots', '4',
                             '--max-history', '16384', '--output', temporary, '--cohort-admission', 'atomic')
            cases = [case for case in SWEEP.make_plan(args)['cases'] if case['slots'] == 2]
            banks = {x: [i] * 20000 for i, x in enumerate('AB')}
            folder = Path(temporary) / 'session'
            folder.mkdir()
            logfile = folder / 'server.log'
            logfile.touch()
            session = {'url': 'http://local', 'props': {'total_slots': 4,
                       'stream_context_limits': {'selected_group': 262144}},
                       'folder': folder, 'command': [], 'boundaries': {x: [90] for x in 'AB'},
                       'labels': None, 'previous': {}}

            def complete(url, payload, count, timeout):
                history = len(payload['prompt'][0])
                slots = [3, 1] if history == 8192 else [1, 3]
                cached = 0 if history == 8192 else 7932
                with logfile.open('a') as log:
                    log.write('stream group bind: selected=2 rows=256 phase=prefill\n'
                              'stream group bind: selected=2 rows=2 phase=decode\nstop processing:\nstop processing:\n')
                return [{'id_slot': slot, 'tokens': list(range(512)), 'token_times': list(range(512)),
                         'timings': {'predicted_n': 512, 'prompt_n': history - cached, 'cache_n': cached},
                         'generation_settings': {'speculative.types': 'none'}} for slot in slots]
            with patch.object(SWEEP, 'stream_completions', side_effect=complete):
                record = SWEEP.run_case(args, cases[0], banks, 1000, {'same': True}, session)
                self.assertEqual(session['cohort_slot_ids'], [3, 1])
                self.assertEqual(record['cached_tokens'], [0, 0])
                with self.assertRaisesRegex(ValueError, 'dataset-to-slot mapping'):
                    SWEEP.run_case(args, cases[1], banks, 1000, {'same': True}, session)
            failed = args.output / 'cases' / cases[1]['id']
            self.assertTrue((failed / 'streams.json').is_file())
            self.assertFalse((failed / 'complete.json').exists())

    def test_growing_prompts_preserve_native_assistant_boundary_and_reusable_prefix(self):
        args = self.args()
        bank = list(range(64))
        boundaries = {'A': [61, 62, 63]}
        case = {'labels': ['A'], 'history_tokens': 16}
        short = SWEEP.case_prompts(args, case, {'A': bank}, boundaries)[0]
        case['history_tokens'] = 24
        long = SWEEP.case_prompts(args, case, {'A': bank}, boundaries)[0]
        self.assertEqual(short, bank[:13] + boundaries['A'])
        self.assertEqual(long[:13], short[:13])
        self.assertEqual(long[-3:], short[-3:])
        self.assertEqual(bank, list(range(64)))
        self.assertEqual(SWEEP.generation_boundary([1, 2, 3, 90, 91], [1, 2, 3]), [90, 91])
        with self.assertRaisesRegex(ValueError, 'boundary|prefix'):
            SWEEP.generation_boundary([1, 2, 3], [1, 8])

    def test_cached_prompt_scoring_checks_total_history_and_reuse_floor(self):
        args = self.args('--modes', 'target', '--slots', '2', '--max-history', '8192')
        case = SWEEP.make_plan(args)['cases'][0]
        rows: list[dict[str, Any]] = [{'id_slot': n, 'tokens': list(range(512)), 'token_times': list(range(512)),
                                       'timings': {'predicted_n': 512, 'prompt_n': 4096, 'cache_n': 4096},
                                       'generation_settings': {'speculative.types': 'none'}} for n in range(2)]
        text = 'stream group bind: selected=2 rows=2 phase=decode\nstop processing: n_tokens=8703\n'
        self.assertEqual(SWEEP.score_case(args, case, rows, text, cache_min=4000)['decode_tps'], 2)
        with self.assertRaisesRegex(ValueError, 'reuse|cached'):
            SWEEP.score_case(args, case, rows, text, cache_min=5000)
        rows[0]['timings']['prompt_n'] = 4095
        with self.assertRaisesRegex(ValueError, 'history|truncated|incomplete'):
            SWEEP.score_case(args, case, rows, text)

    def test_completed_stream_with_driver_error_is_never_scored(self):
        args = self.args('--modes', 'target', '--slots', '1', '--max-history', '8192')
        case = SWEEP.make_plan(args)['cases'][0]
        rows = [{'id_slot': 0, 'tokens': list(range(512)), 'token_times': list(range(512)),
                 'timings': {'predicted_n': 512, 'prompt_n': 8192, 'cache_n': 0},
                 'generation_settings': {'speculative.types': 'none'}}]
        for error in ('CUDA_ERROR_OUT_OF_MEMORY', 'CUDA_ERROR_ILLEGAL_ADDRESS'):
            with self.assertRaisesRegex(ValueError, 'runtime error'):
                SWEEP.score_case(args, case, rows, '[CUDA][E] ' + error)

    def test_cohort_requests_pin_slots_and_start_concurrently(self):
        barrier = threading.Barrier(2)
        bodies = []

        def complete(url, body, count, timeout):
            bodies.append(body)
            barrier.wait(timeout=3)
            self.assertEqual(count, 1)
            return [{'id_slot': body['id_slot'], 'tokens': [1, 2, 3], 'token_times': [1, 2, 3]}]

        with patch.object(SWEEP, 'stream_completions', side_effect=complete):
            rows = SWEEP.stream_pinned_cohort('http://local/completion', [[1], [2]], {'cache_prompt': True}, 10)
        self.assertEqual([r['id_slot'] for r in rows], [0, 1])
        self.assertEqual({b['id_slot'] for b in bodies}, {0, 1})
        self.assertTrue(all(b['cache_prompt'] for b in bodies))

    def test_reused_fit_rejects_changed_runtime_and_does_not_launch_probes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.args('--modes', 'target', '--slots', '2', '--arena-fits-from', str(root), '--output', str(root / 'new'))
            source = {'arguments': vars(args).copy(), 'runtime': {'server': 'hash'}, 'hardware': {'gpu': 'same'},
                      'backend_environment': {}, 'models': {'target': {'sha256': 'model'}}}
            source['arguments'] = {k: str(v) if isinstance(v, Path) else v for k, v in source['arguments'].items()}
            args._run_identity = copy.deepcopy(source)
            args._fit_inputs = {'tokens': {}, 'generation_boundaries': {x: {'tokens': [90]} for x in 'AB'}}
            args._fit_banks = {x: list(range(20000)) for x in 'AB'}
            SWEEP.write_json(root / 'identity.json', source)
            report = {'arena_mib': 1234, 'next_mib_rejected': 1235, 'context_size': 262144,
                      'context_semantics': {'slots': 2}, 'spec_mode': 'none', 'startup_warmup': False,
                      'max_observed_text_decode_selection': 2}
            SWEEP.write_json(root / 'fits/target-n2/result.json', report)
            with patch.object(SWEEP, 'finder', side_effect=AssertionError('fit repeated')), \
                    patch.object(SWEEP, 'prefix_arena_probe', return_value={'fits': True, 'arena_mib': 1234}, create=True):
                self.assertEqual(SWEEP.fit_arena(args, 'target', 2), 1218)
            source['runtime']['server'] = 'changed'
            SWEEP.write_json(root / 'identity.json', source)
            with self.assertRaisesRegex(ValueError, 'runtime|configuration'):
                SWEEP.fit_arena(args, 'target', 2)

    def test_cached_ceiling_is_requalified_before_subtracting_the_reserve_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '3', '--output', temporary)
            args._run_identity = {'arguments': {}, 'runtime': {}, 'models': {}, 'hardware': {}, 'backend_environment': {}}
            args._fit_inputs = {'tokens': {}, 'generation_boundaries': {x: {'tokens': [90]} for x in 'ABC'}}
            args._fit_banks = {x: list(range(20000)) for x in 'ABC'}
            report = {'arena_mib': 1234, 'next_mib_rejected': 1235, 'context_size': 262144,
                      'context_semantics': {'slots': 3}, 'spec_mode': 'none', 'startup_warmup': False,
                      'max_observed_text_decode_selection': 3}
            SWEEP.write_json(args.output / 'fits/target-n3/result.json', report)

            def probe(config, mode, slots, candidate, fingerprint):
                return {'fits': candidate <= 1232, 'arena_mib': candidate, 'observations': []}

            def search(initial, operation):
                self.assertEqual(initial, 1234)
                self.assertFalse(operation(1234))
                self.assertTrue(operation(1232))
                self.assertFalse(operation(1233))
                return 1232

            with patch.object(SWEEP, 'prefix_arena_probe', side_effect=probe, create=True) as probes, \
                    patch.object(SWEEP, 'finder') as finder:
                finder.return_value.SWEEP.find_max_arena_mib.side_effect = search
                self.assertEqual(SWEEP.fit_arena(args, 'target', 3), 1216)
                self.assertEqual(probes.call_count, 3)
            with patch.object(SWEEP, 'prefix_arena_probe', side_effect=AssertionError('qualification repeated'), create=True):
                self.assertEqual(SWEEP.fit_arena(args, 'target', 3), 1216)

    def test_mixed_prefix_qualification_exercises_four_successive_shapes_for_each_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'dflash-k4v', '--slots', '1', '--output', temporary)
            args._fit_inputs = {'generation_boundaries': {x: {'tokens': [90]} for x in 'AB'}}
            args._fit_banks = {x: list(range(40000)) for x in 'AB'}
            with patch.object(SWEEP, 'persistent_server'), patch.object(SWEEP, 'run_case', return_value={}) as run:
                result = SWEEP.prefix_arena_probe(args, 'dflash-k4v', 1, 1234, 'mixed-shapes')
            self.assertTrue(result['fits'])
            self.assertEqual([(call.args[1]['labels'], call.args[1]['history_tokens']) for call in run.call_args_list],
                             [([label], history) for label in 'AB' for history in (8192, 16384, 24576, 32768)])

    def test_completed_mixed_prefix_proof_cannot_stop_after_two_contexts(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'dflash-k4v', '--slots', '1', '--output', temporary)
            args._run_identity = {'same': True}
            for histories in ((8192, 16384), (24576, 32768)):
                for label in 'AB':
                    for history in histories:
                        case = {'id': label + str(history), 'mode': 'dflash-k4v', 'slots': 1,
                                'labels': [label], 'history_tokens': history}
                        folder = args.output / 'cases' / case['id']
                        SWEEP.write_json(folder / 'streams.json', [])
                        record = {'score': {'case': case}, 'identity': {'run': args._run_identity},
                                  'arena_mib': 1234, 'streams_sha256': SWEEP.digest(folder / 'streams.json'),
                                  'server_session': 'same', 'cache_min': history - 8192}
                        SWEEP.write_json(folder / 'complete.json', record)
                evidence = SWEEP.prefix_benchmark_proof(args, 'dflash-k4v', 1, 1234)
                if histories[-1] == 16384:
                    self.assertIsNone(evidence)
                else:
                    self.assertEqual(len(evidence), 8)

    def test_one_server_keeps_each_serial_history_and_case_logs_separate_and_resumes(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '1', '--max-history', '16384', '--output', temporary)
            plan = SWEEP.make_plan(args)
            banks = {'A': [1] * 20000, 'B': [2] * 20000}
            inputs = {'tokens': {}, 'generation_boundaries': {x: {'tokens': [90], 'sha256': 'native'} for x in banks}}
            state: dict[str, Any] = {'label': None, 'history': 0, 'requests': 0, 'erases': 0}
            logfile = None

            @contextmanager
            def server(config, command, folder, env=None):
                nonlocal logfile
                folder.mkdir(parents=True)
                logfile = folder / 'server.log'
                logfile.write_text('startup\n')
                self.assertEqual(command[command.index('--ctx-size') + 1], '262144')
                self.assertIn('--slot-save-path', command)
                yield 'http://local'

            def request(url, body=None, timeout=0):
                if url.endswith('/props'):
                    return {'total_slots': 1}
                self.assertIn('/slots/0?action=erase', url)
                state.update(label=None, history=0, erases=state['erases'] + 1)
                return {'n_erased': 1}

            def complete(url, body, count, timeout):
                assert logfile is not None
                self.assertTrue(body['cache_prompt'])
                self.assertEqual(body['id_slot'], 0)
                label, history = body['prompt'][0], len(body['prompt'])
                cached = max(0, state['history'] - 260) if state['label'] == label else 0
                state.update(label=label, history=history, requests=state['requests'] + 1)
                with logfile.open('a') as output:
                    output.write(f"request_marker={state['requests']}\nstop processing: n_tokens=8703\n")
                return [{'id_slot': 0, 'tokens': list(range(512)), 'token_times': list(range(512)),
                         'timings': {'predicted_n': 512, 'prompt_n': history - cached, 'cache_n': cached},
                         'generation_settings': {'speculative.types': 'none'}}]

            with patch.object(SWEEP, 'server_process', side_effect=server) as launches, \
                    patch.object(SWEEP, 'fit_arena', return_value=1000), \
                    patch.object(SWEEP, 'request_json', side_effect=request), \
                    patch.object(SWEEP, 'stream_completions', side_effect=complete):
                records = list(SWEEP.measure_records(args, plan, banks, inputs, {'same': True}, {'target': {}}))
            self.assertEqual(launches.call_count, 1)
            self.assertEqual(state['requests'], 4)
            self.assertEqual(state['erases'], 1)
            self.assertEqual([r['cached_tokens'] for r in records], [[0], [7932], [0], [7932]])
            for index, record in enumerate(records, 1):
                text = (Path(record['artifact_directory']) / 'server.log').read_text()
                self.assertEqual(text.count('request_marker='), 1)
                self.assertIn(f'request_marker={index}', text)
            with patch.object(SWEEP, 'server_process', side_effect=AssertionError('completed run restarted')), \
                    patch.object(SWEEP, 'fit_arena', return_value=1000):
                resumed = list(SWEEP.measure_records(args, plan, banks, inputs, {'same': True}, {'target': {}}))
            self.assertEqual([r['streams_sha256'] for r in resumed], [r['streams_sha256'] for r in records])

    def partial_resume_fixture(self, stop_after=1, corrupt_replay=False):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args('--modes', 'target', '--slots', '1', '--max-history', '16384', '--output', temporary)
            plan = SWEEP.make_plan(args)
            banks = {'A': [1] * 20000, 'B': [2] * 20000}
            inputs = {'tokens': {}, 'generation_boundaries': {x: {'tokens': [90], 'sha256': 'native'} for x in banks}}
            state: dict[str, Any] = {'label': None, 'history': 0, 'requests': 0, 'erases': 0}
            logfile = None

            @contextmanager
            def server(config, command, folder, env=None):
                nonlocal logfile
                folder.mkdir(parents=True)
                logfile = folder / 'server.log'
                logfile.write_text('startup\n')
                state.update(label=None, history=0)
                yield 'http://local'

            def request(url, body=None, timeout=0):
                if url.endswith('/props'):
                    return {'total_slots': 1}
                self.assertIn('/slots/0?action=erase', url)
                state.update(label=None, history=0, erases=state['erases'] + 1)
                return {'n_erased': 1}

            def complete(url, body, count, timeout):
                assert logfile is not None
                self.assertTrue(body['cache_prompt'])
                label, history = body['prompt'][0], len(body['prompt'])
                cached = max(0, state['history'] - 260) if state['label'] == label else 0
                state.update(label=label, history=history, requests=state['requests'] + 1)
                with logfile.open('a') as output:
                    output.write('stop processing: n_tokens=8703\n')
                tokens = list(range(512))
                reported_cache = cached
                if corrupt_replay and state['requests'] == stop_after + 1:
                    if corrupt_replay == 'counts':
                        reported_cache += 1
                    else:
                        tokens[-1] = 510
                return [{'id_slot': 0, 'tokens': tokens, 'token_times': list(range(512)),
                         'timings': {'predicted_n': 512, 'prompt_n': history - reported_cache, 'cache_n': reported_cache},
                         'generation_settings': {'speculative.types': 'none'}}]

            with patch.object(SWEEP, 'server_process', side_effect=server) as launches, \
                    patch.object(SWEEP, 'request_json', side_effect=request), \
                    patch.object(SWEEP, 'stream_completions', side_effect=complete):
                iterator = SWEEP.measure_records(args, plan, banks, inputs, {'same': True}, {'target': {'1': 1000}})
                saved = [next(iterator) for _ in range(stop_after)]
                iterator.close()
                originals = {case['id']: {name: SWEEP.digest(args.output / 'cases' / case['id'] / name)
                                          for name in ['complete.json', 'streams.json']}
                             for case in plan['cases'][:stop_after]}
                if corrupt_replay:
                    with self.assertRaisesRegex(RuntimeError, 'replay|reconstruct'):
                        list(SWEEP.measure_records(args, plan, banks, inputs, {'same': True}, {'target': {'1': 1000}}))
                    self.assertFalse((args.output / 'cases' / plan['cases'][stop_after]['id'] / 'complete.json').exists())
                else:
                    records = list(SWEEP.measure_records(args, plan, banks, inputs, {'same': True}, {'target': {'1': 1000}}))
                    self.assertEqual([r['cached_tokens'] for r in records], [[0], [7932], [0], [7932]])
                    self.assertEqual([r['streams_sha256'] for r in records[:stop_after]], [r['streams_sha256'] for r in saved])
                    self.assertEqual(state['requests'], 4 + stop_after)
                    self.assertEqual(state['erases'], 1 + int(stop_after >= 3))
                self.assertEqual(launches.call_count, 2)
                for case, files in originals.items():
                    for name, digest in files.items():
                        self.assertEqual(SWEEP.digest(args.output / 'cases' / case / name), digest)

    def test_partial_resume_reconstructs_prefix_without_replacing_successful_timings(self):
        for stop_after in [1, 3]:
            with self.subTest(stop_after=stop_after):
                self.partial_resume_fixture(stop_after)

    def test_partial_resume_rejects_changed_reconstructed_tokens_before_new_measurement(self):
        self.partial_resume_fixture(corrupt_replay=True)

    def test_partial_resume_rejects_changed_reconstructed_work_counts_before_new_measurement(self):
        self.partial_resume_fixture(corrupt_replay='counts')


if __name__ == '__main__':
    unittest.main()
