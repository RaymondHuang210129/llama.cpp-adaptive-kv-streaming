from pathlib import Path
import importlib.util
import io
import os
import unittest
import tempfile
import json
import urllib.request
from unittest.mock import patch
from typing import Any
root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('ms12_finder', root / 'benchmarks/find-max-arena.py')
assert spec and spec.loader
finder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finder)


class MultiSlotFinder(unittest.TestCase):

    def args(self, *extra):
        return finder.arguments(['--model', 'model.gguf', '--context-size', '8192', *extra])

    def test_capacity_debug_is_enabled_for_probes_without_changing_launch_verbosity(self):
        for slots, verbosity in ((1, 3), (4, 3), (4, 4), (4, 5)):
            with self.subTest(slots=slots, verbosity=verbosity):
                args = self.args('--parallel', str(slots), '--verbosity', str(verbosity))
                probe = finder.probe_server_command(args, 1024)
                launch = finder.server_command(args, 1024)
                self.assertEqual(probe[probe.index('-lv') + 1], str(5 if slots > 1 else verbosity))
                self.assertEqual(launch[launch.index('-lv') + 1], str(verbosity))
                self.assertEqual(args.verbosity, verbosity)

    def test_checkpoint_limit_reaches_every_emitted_server_command(self):
        self.assertNotIn('--ctx-checkpoints', finder.server_command(self.args(), 1024))
        for count in (0, 1, 8, 32):
            args = self.args('--parallel', '4', '--ctx-checkpoints', str(count))
            command = finder.server_command(args, 1024)
            self.assertIn('--ctx-checkpoints', command)
            self.assertEqual(command[command.index('--ctx-checkpoints') + 1], str(count))
            self.assertEqual(command.count('--ctx-checkpoints'), 1)
        for count in (-1, 2**31):
            with self.assertRaises(SystemExit):
                self.args('--ctx-checkpoints', str(count))

    def test_fit_report_and_launch_text_preserve_the_selected_checkpoint_limit(self):
        for count in (None, 8):
            with tempfile.TemporaryDirectory() as temporary:
                extra = [] if count is None else ['--ctx-checkpoints', str(count)]
                args = self.args('--output', temporary, '--arena-reserve-mib', '0', '--no-warmup', *extra)

                def probe(config, arena):
                    self.assertEqual(config.ctx_checkpoints, count)
                    return {'arena_mib': arena, 'fits': arena == 1024, 'timings': {}}

                def search(initial, checked):
                    self.assertTrue(checked(1024))
                    self.assertFalse(checked(1025))
                    return 1024
                with patch.object(finder, 'probe', side_effect=probe), \
                        patch.object(finder.SWEEP, 'find_max_arena_mib', side_effect=search), \
                        patch('sys.stdout', new=io.StringIO()):
                    report = finder.fit(args)
                if count is None:
                    self.assertNotIn('ctx_checkpoints', report)
                else:
                    self.assertEqual(report.get('ctx_checkpoints'), count)
                    self.assertIn('--ctx-checkpoints', report['posix_shell_command'])
                    self.assertIn('--ctx-checkpoints', report['powershell_command'])

    def test_probe_captures_driver_diagnostics_without_changing_the_parent_environment(self):
        with patch.dict(os.environ, {'CUDA_LOG_FILE': 'separate-driver.log'}):
            self.assertEqual(finder.environment()['CUDA_LOG_FILE'], 'stderr')
            self.assertEqual(os.environ['CUDA_LOG_FILE'], 'separate-driver.log')

    def test_two_slots_keep_context_per_slot_and_selected_group(self):
        args = self.args('--parallel', '2')
        command = finder.server_command(args, 1024)
        self.assertEqual(command[command.index('--parallel') + 1], '2')
        self.assertIn('--kv-unified', command)
        self.assertEqual(command[command.index('--ctx-size') + 1], '8192')
        self.assertEqual(finder.context_semantics(args), {'slots': 2, 'per_slot': 8192, 'selected_group': 8192, 'all_histories': 16384})

    def test_configured_N_probes_every_logical_id_and_a_real_joint_group(self):
        for count in (3, 4, 8, 256):
            with self.subTest(count=count):
                args = self.args('--parallel', str(count), '--context-size', '262144', '--probe-mode', 'preflight')
                command = finder.server_command(args, 1024)
                self.assertIn('--kv-unified', command)
                self.assertEqual(finder.context_semantics(args)['all_histories'], 262144 * count)
                profiles = finder.multi_slot_probe_profiles(args)
                self.assertEqual([row['slots'] for row in profiles[:count]], [[slot] for slot in range(count)])
                joint = next(row for row in profiles if row['label'] == 'joint')
                self.assertEqual(joint['slots'], list(range(count)))
                self.assertEqual(joint['selected_max'], count)
                self.assertLessEqual(sum(joint['prompt_tokens']) + count * (args.decode_tokens + 15), args.context_size)
                props = {'total_slots': count, 'stream_context_limits': dict(finder.context_semantics(args), selected_storage=262144)}
                finder.validate_context_semantics(args, props)
                props['stream_context_limits']['all_histories'] -= 1
                with self.assertRaisesRegex(RuntimeError, 'context'):
                    finder.validate_context_semantics(args, props)

    def test_joint_probes_respect_complete_native_verification_blocks(self):
        args = self.args('--parallel', '64', '--context-size', '262144', '--spec-mode', 'dflash',
                         '--model-draft', 'draft.gguf', '--batch-size', '16', '--ubatch-size', '16', '--probe-mode', 'preflight')
        profiles = finder.multi_slot_probe_profiles(args)
        joint = next(row for row in profiles if row['label'] == 'joint')
        self.assertEqual(joint['selected_max'], 2)
        self.assertEqual(joint['slots'], [0,1])
        self.assertEqual(len([row for row in profiles if row['label'].startswith('single-')]), 64)
        unequal = next(row for row in profiles if row['label'] == 'asymmetric')
        self.assertNotEqual(unequal['prompt_tokens'][0], unequal['prompt_tokens'][1])
        self.assertEqual(unequal['selected_max'], 2)

    def test_selected_probe_count_is_distinct_from_logical_capacity(self):
        args = self.args('--parallel','4','--probe-selected','2','--probe-mode','preflight')
        self.assertEqual(finder.context_semantics(args)['slots'],4)
        self.assertEqual(finder.context_semantics(args)['all_histories'],32768)
        profiles=finder.multi_slot_probe_profiles(args)
        self.assertEqual([row['slots'] for row in profiles[:4]],[[0],[1],[2],[3]])
        joint=next(row for row in profiles if row['label']=='joint')
        self.assertEqual(joint['slots'],[0,1])
        self.assertEqual(joint['selected_max'],2)
        for selected in ('0','5'):
            with self.assertRaises(SystemExit):
                self.args('--parallel','4','--probe-selected',selected)

    def test_rejects_counts_outside_native_sequence_contract(self):
        for count in (0, -1, 257):
            with self.subTest(count=count), self.assertRaises(SystemExit):
                self.args('--parallel', str(count))

    def test_explicit_no_warmup_is_forwarded_without_changing_probe_count(self):
        args=self.args('--parallel','4','--probe-selected','2','--no-warmup')
        self.assertIn('--no-warmup',finder.server_command(args,1024))
        self.assertNotIn('--no-warmup',finder.server_command(self.args(),1024))
        self.assertEqual(next(row for row in finder.multi_slot_probe_profiles(args) if row['label']=='joint')['selected_max'],2)

    def test_explicit_server_loads_its_own_runtime_instead_of_an_older_build(self):
        server=Path('/tmp/ms16-runtime/bin/llama-server').resolve()
        old=str(root / 'build-upstream-attention-port/bin')
        variable='PATH' if os.name=='nt' else 'LD_LIBRARY_PATH'
        cuda=str(Path('/usr/local/cuda/lib64').resolve())
        with patch.object(finder.SWEEP,'server_environment',return_value={variable:os.pathsep.join([old,cuda]),
                                                                          'GGML_CUDA_ENABLE_UNIFIED_MEMORY':'1'}):
            env=finder.environment(server)
        paths=env[variable].split(os.pathsep)
        self.assertEqual(paths[0],str(server.parent))
        self.assertNotIn(old,paths)
        self.assertIn(cuda,paths)
        self.assertNotIn('GGML_CUDA_ENABLE_UNIFIED_MEMORY',env)

    @unittest.skipIf(os.name=='nt', 'runtime library hashing uses Linux /proc maps')
    def test_runtime_library_hashing_handles_spaces_without_python_311(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            library=directory / 'libllama runtime.so'
            library.write_bytes(b'pinned native runtime')
            maps=directory / 'maps'
            maps.write_text('0-1 r-xp 0 00:00 0 ' + str(library) + '\n')

            def path(value):
                return maps if value=='/proc/12345/maps' else Path(value)
            with patch.object(finder,'Path',side_effect=path), patch.object(finder.hashlib,'file_digest',None,create=True):
                rows=finder.loaded_runtime_libraries(12345)
            self.assertEqual(rows,[{'path':str(library),'sha256':finder.hashlib.sha256(library.read_bytes()).hexdigest()}])

    def test_single_slot_command_and_workload_remain_the_default(self):
        args = self.args()
        self.assertEqual(args.parallel, 1)
        self.assertEqual(finder.multi_slot_probe_profiles(args), [])
        self.assertEqual(finder.server_command(args, 1024)[finder.server_command(args, 1024).index('--parallel') + 1], '1')

    def test_preflight_includes_a_wide_final_microbatch_for_draft_prefill(self):
        args=self.args('--parallel','3','--context-size','262144','--probe-mode','preflight',
                       '--spec-mode','dflash','--model-draft','draft.gguf','--decode-tokens','16')
        profiles=finder.multi_slot_probe_profiles(args)
        regular=next(row for row in profiles if row['label']=='joint')
        wide=next(row for row in profiles if row['label']=='joint-wide-tail')
        self.assertEqual(wide['slots'],[0,1,2])
        self.assertEqual(wide['selected_max'],3)
        self.assertLess(wide['prompt_tokens'][0],regular['prompt_tokens'][0])
        chunk=min(args.batch_size,args.ubatch_size) //3
        for held_back in range(args.draft_length +1):
            self.assertGreater((wide['prompt_tokens'][0] -held_back) %chunk,16)
        self.assertLessEqual(sum(wide['prompt_tokens']) +3 *(args.decode_tokens +15),args.context_size)
        full=self.args('--parallel','3','--context-size','262144','--probe-mode','full')
        self.assertFalse(any(row['label']=='joint-wide-tail' for row in finder.multi_slot_probe_profiles(full)))

    def test_bounded_probes_cover_both_single_members_and_joint_group(self):
        args = self.args('--parallel', '2', '--probe-mode', 'preflight')
        profiles = finder.multi_slot_probe_profiles(args)
        self.assertEqual([x['label'] for x in profiles], ['single-0', 'single-1', 'joint', 'joint-wide-tail'])
        self.assertEqual([x['slots'] for x in profiles], [[0], [1], [0, 1], [0, 1]])
        for x in profiles:
            self.assertLessEqual(sum(x['prompt_tokens']) + len(x['slots']) * (args.decode_tokens + 15), args.context_size)

    def test_full_default_workload_adds_real_overbudget_serialized_selection(self):
        args = self.args('--parallel', '2')
        profiles = finder.multi_slot_probe_profiles(args)
        serial = next((x for x in profiles if x['label'] == 'serialized'))
        self.assertGreater(sum(serial['prompt_tokens']), args.context_size)
        self.assertEqual(serial['selected_max'], 1)
        for n in serial['prompt_tokens']:
            self.assertLessEqual(n + args.decode_tokens + 15, args.context_size)

    def test_server_context_limits_are_checked_before_publishing_capacity(self):
        args = self.args('--parallel', '2')
        props = {'total_slots': 2, 'stream_context_limits': {'per_slot': 8192, 'selected_group': 8192, 'all_histories': 16384, 'selected_storage': 8192}}
        finder.validate_context_semantics(args, props)
        props['stream_context_limits']['per_slot'] = 4096
        with self.assertRaisesRegex(RuntimeError, 'context'):
            finder.validate_context_semantics(args, props)

    def test_group_vision_reports_retired_loans_and_zero_selected_device_state(self):
        shape = {'width': 32, 'height': 32, 'image_tokens': 1, 'weight_bytes': 1024, 'compute_bytes': 768, 'workspace': {'graph_bytes': 256, 'operator_bytes': 256, 'library_bytes': 256, 'padding_bytes': 0, 'total_bytes': 768}}
        line = 'vision_group_phase: parent=1048576 weights=1024 compute=768 graph=256 operator=256 library=256 padding=0 grants_after=0 selected_state_bytes=0 image_width=32 image_height=32 image_tokens=1'
        rows = finder.check_vision_phases(line + '\n' + line, [shape, shape], 1)
        self.assertEqual(len(rows), 2)
        with self.assertRaises(RuntimeError):
            finder.check_vision_phases(line.replace('grants_after=0', 'grants_after=1'), [shape], 1)

    def test_runtime_probes_validate_every_member_and_real_selection_shape(self):
        args = self.args('--parallel', '2', '--probe-mode', 'preflight', '--decode-tokens', '8')
        with tempfile.TemporaryDirectory() as temporary:
            args.output = Path(temporary)
            log = args.output / 'server.log'
            log.write_text('')
            calls = []

            def request(url, body, **kwargs):
                prompts = body['prompt'] if isinstance(body['prompt'][0], list) else [body['prompt']]
                slots = list(range(len(prompts))) if len(prompts) == 2 else [body['id_slot']]
                with log.open('a') as output:
                    output.write('stream group bind: selected=' + str(len(prompts)) + ' rows=2 phase=decode revision=1\n')
                calls.append(body)
                rows = [{'id_slot': slot, 'tokens': list(range(8)), 'timings': {'cache_n': 0, 'prompt_n': len(prompt), 'predicted_n': 8}} for slot, prompt in zip(slots, prompts)]
                return rows if len(rows) == 2 else rows[0]
            with patch.object(finder, 'request_json', side_effect=request), patch.object(finder, 'request_completion_group', side_effect=request):
                rows = finder.multi_slot_requests(args, 'http://unused', list(range(4096)), 1024, log)
            self.assertEqual(len(calls), 4)
            self.assertEqual(sum((len(row['responses']) for row in rows)), 6)
            self.assertEqual(rows[-1]['decode_selections'], [2])

    def test_paired_image_probe_requires_two_complete_independent_responses(self):
        args = self.args('--parallel', '2', '--mmproj', 'vision.gguf', '--decode-tokens', '8')
        row = {'tokens': list(range(8)), 'timings': {'cache_n': 0, 'prompt_n': 65, 'predicted_n': 8}}
        with patch.object(finder, 'request_completion_group', return_value=[dict(row, id_slot=0), dict(row, id_slot=1)]) as request:
            self.assertEqual(len(finder.image_slot_requests(args, 'http://unused', 'Describe ' + finder.MARKER, ['encoded'])), 2)
            self.assertEqual(len(request.call_args.args[1]['prompt']), 2)
        with patch.object(finder, 'request_completion_group', return_value=[dict(row, id_slot=0)]):
            with self.assertRaisesRegex(RuntimeError, 'incomplete'):
                finder.image_slot_requests(args, 'http://unused', finder.MARKER, ['encoded'])

    def test_subset_text_probe_accepts_actual_slots_and_rejects_invalid_ids(self):
        args = self.args('--parallel', '4', '--probe-selected', '2', '--decode-tokens', '8')
        profile = {'label': 'joint', 'slots': [0, 1], 'prompt_tokens': [1024, 1024], 'selected_max': 2}
        for ids, valid in [([0, 2], True), ([3, 1], True), ([1, 1], False), ([0, 4], False), ([False, 2], False)]:
            with self.subTest(ids=ids), tempfile.TemporaryDirectory() as temporary:
                args.output = Path(temporary)
                log = args.output / 'server.log'
                log.write_text('')

                def request(*unused, **kwargs):
                    with log.open('a') as output:
                        output.write('stream group bind: selected=2 rows=8 phase=decode revision=1\n')
                    return [{'id_slot': slot, 'tokens': list(range(8)),
                             'timings': {'cache_n': 0, 'prompt_n': 1024, 'predicted_n': 8}} for slot in ids]
                with patch.object(finder, 'multi_slot_probe_profiles', return_value=[profile]), \
                        patch.object(finder, 'request_completion_group', side_effect=request):
                    if valid:
                        try:
                            rows = finder.multi_slot_requests(args, 'http://unused', list(range(4096)), 1024, log)
                        except RuntimeError as error:
                            self.fail('unpinned groups may use any distinct configured slots: ' + str(error))
                        self.assertEqual(rows[0]['actual_slot_ids'], ids)
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'independent slots'):
                            finder.multi_slot_requests(args, 'http://unused', list(range(4096)), 1024, log)

    def test_subset_image_probe_accepts_nonconsecutive_configured_slots(self):
        args = self.args('--parallel', '4', '--probe-selected', '2', '--mmproj', 'vision.gguf', '--decode-tokens', '8')
        row = {'tokens': list(range(8)), 'timings': {'cache_n': 0, 'prompt_n': 65, 'predicted_n': 8}}
        for ids, valid in [([0, 2], True), ([3, 1], True), ([1, 1], False), ([0, 4], False), ([False, 2], False)]:
            with self.subTest(ids=ids), patch.object(finder, 'request_completion_group',
                                                     return_value=[dict(row, id_slot=slot) for slot in ids]):
                if valid:
                    try:
                        rows = finder.image_slot_requests(args, 'http://unused', 'Describe ' + finder.MARKER, ['encoded'])
                    except RuntimeError as error:
                        self.fail('image groups may use any distinct configured slots: ' + str(error))
                    self.assertEqual([result['id_slot'] for result in rows], ids)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'independent configured slots'):
                        finder.image_slot_requests(args, 'http://unused', 'Describe ' + finder.MARKER, ['encoded'])

    def test_batched_completion_transport_accepts_arrays_without_weakening_object_requests(self):
        with patch.object(urllib.request, 'urlopen') as opened:
            opened.return_value.__enter__.return_value.read.return_value = json.dumps([{'id_slot': 0}, {'id_slot': 1}]).encode()
            self.assertEqual(finder.request_completion_group('http://unused', {'prompt': [[1], [2]]}, timeout=5), [{'id_slot': 0}, {'id_slot': 1}])
            opened.return_value.__enter__.return_value.read.return_value = b'[{},null]'
            with self.assertRaises(RuntimeError):
                finder.request_completion_group('http://unused', {'prompt': [[1], [2]]}, timeout=5)

    def test_group_counter_barriers_keep_exact_totals_and_copy_has_no_neural_forward(self):
        zero = {'generated_tokens': 0, 'accepted_tokens': 0, 'accept_calls': 0, 'prediction_forwards': 0}
        completed = [{'label': 'image-miss', 'timings': {'draft_n': 7, 'draft_n_accepted': 3}}, {'label': 'image-copy', 'timings': {'draft_n': 7, 'draft_n_accepted': 7}}]
        groups = [{'label': 'image-miss', 'members': 1, 'timings': completed[0]['timings'], 'source_stats': {'draft-dflash': dict(zero, generated_tokens=7, accepted_tokens=3, accept_calls=1, prediction_forwards=1), 'ngram-map-k4v': dict(zero)}}, {'label': 'image-copy', 'members': 1, 'timings': completed[1]['timings'], 'source_stats': {'draft-dflash': dict(zero), 'ngram-map-k4v': dict(zero, generated_tokens=7, accepted_tokens=7, accept_calls=1)}}]
        with patch.object(finder, 'validate_mixed_sources', return_value={'draft-dflash': {}, 'ngram-map-k4v': {}}):
            finder.validate_completed_image_sources('', completed, groups=groups)
            groups[1]['source_stats']['draft-dflash']['prediction_forwards'] = 1
            with self.assertRaises(RuntimeError):
                finder.validate_completed_image_sources('', completed, groups=groups)

    def test_copy_proof_charges_the_configured_cold_lookup_fallbacks(self):
        zero = dict(generated_tokens=0, accepted_tokens=0, accept_calls=0, prediction_forwards=0)
        timings = dict(draft_n=8, draft_n_accepted=8)
        group: dict[str, Any] = dict(label='image-copy', members=1, timings=timings, source_stats={
            'draft-dflash': dict(zero, generated_tokens=1, accepted_tokens=1, accept_calls=1, prediction_forwards=1),
            'ngram-map-k4v': dict(zero, generated_tokens=7, accepted_tokens=7, accept_calls=1)})
        with patch.object(finder, 'validate_mixed_sources', return_value={'draft-dflash': {}, 'ngram-map-k4v': {}}):
            finder.validate_completed_image_sources('', [dict(label='image-copy', timings=timings)],
                                                    groups=[group], ngram_min_hits=2)
            group['source_stats']['draft-dflash']['prediction_forwards'] = 2
            with self.assertRaises(RuntimeError):
                finder.validate_completed_image_sources('', [dict(label='image-copy', timings=timings)],
                                                        groups=[group], ngram_min_hits=2)


if __name__ == '__main__':
    unittest.main()
