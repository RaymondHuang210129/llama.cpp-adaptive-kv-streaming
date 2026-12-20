#!/usr/bin/env python3
"""Reproduce Oceanus SWE slot/context curves with a caller-selected model and GPU."""
import argparse
from contextlib import contextmanager, ExitStack
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'server-ab'))
from recurrent_measurement import decode_window, stream_completions  # noqa: E402
from server_ab import request_json  # noqa: E402

DATASET = 'nvidia/Open-SWE-Traces'
DATASET_REVISION = '4fa4c2ae9afc6b397bc50391d43450c79993c138'
PUBLISHED_MODEL_SHA256 = '40fac4050e940397dbf13087afd50f4734a11805bf9d65ef8ddd7483470e6199'
PUBLISHED_TOKEN_SHA256 = {
    'A': '473e2545475d6d3dd14c273d2cabef901f49a9d02319b90648d619294cc254a8',
    'B': 'ef88546152866015c9158afd254dbb614818ed2b83c74bcbcc7f2a038ef88b21',
    'C': '07dd46d20d423c3522bfc070f739e7b14b7f7b55f4d3516c729eaa8b70c9488a',
    'D': '143123933faca3a2a40b80c1b6093ca1aa41f28c4d5cd74252c172fbb0cd23cb',
}
SHARDS = {
    'minisweagent': {'path': 'data/minisweagent/qwen38_27b/swe-rebench-v2/train-00004-of-00022.parquet',
                     'bytes': 254284293, 'sha256': '8cc8fe7e8e554c780e5c2f6d909e4d18618ac291e6e85ac7a91b97f3b47bb471'},
    'openhands': {'path': 'data/openhands/qwen38_27b/swe-rebench-v2/train-00001-of-00006.parquet',
                  'bytes': 385849856, 'sha256': '9ce0b21a1db8c4e47bf2ec952ce67d3b584f2dc8fb3738ff9e1ffac5a26af355'},
}
HISTORIES = [
    {'label': 'A', 'shard': 'minisweagent', 'row': 351, 'assistant': 439, 'repo': 'rust-lang/rust-analyzer',
        'instance_id': 'rust-lang__rust-analyzer-13854', 'trajectory_id': 'd3b99c19-5573-426b-b68c-38cbe46570c3',
        'request_sha256': '17ebde020bbda4be43ebdb539a7a76604714a11ee4da681b5bb87075a52dd7a9'},
    {'label': 'B', 'shard': 'minisweagent', 'row': 1289, 'assistant': 458, 'repo': 'Kozea/WeasyPrint',
        'instance_id': 'kozea__weasyprint-843', 'trajectory_id': 'b3d141be-abc0-477d-a967-051ae73aff70',
        'request_sha256': '18461c4d50103b221684be4ef514100713932e293ba62c3f863eaa11987b05ff'},
    {'label': 'C', 'shard': 'openhands', 'row': 628, 'assistant': 397, 'repo': 'kubernetes/kops',
        'instance_id': 'kubernetes__kops-16605', 'trajectory_id': 'af53397e-f434-44ea-a60a-5609dc5c703f',
        'request_sha256': '7d2f2f952ee10bc322463a16ef786a469cc42f46b1c23cc63036962314461a77'},
    {'label': 'D', 'shard': 'openhands', 'row': 876, 'assistant': 340, 'repo': 'elastic/synthetics',
        'instance_id': 'elastic__synthetics-488', 'trajectory_id': '1373d637-7e2d-4460-bf21-caa03c3dce79',
        'request_sha256': '0deff8bb52a2f751b42c95300c0ce92a56bbf2643c7de9cbbd99847eeef31a93'},
]
MODES = {'target': 'none', 'mtp': 'draft-mtp', 'dflash': 'draft-dflash', 'dflash-k4v': 'ngram-map-k4v,draft-dflash'}
KV_TYPES = ('f16', 'bf16', 'q8_0', 'q4_0', 'q4_1', 'q5_0', 'q5_1')
MAX_BYTES = 8 * 1024 * 1024
_finder = None


def log(message):
    sys.stdout.write(str(message) + '\n')
    sys.stdout.flush()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1048576), b''):
            result.update(chunk)
    return result.hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def identity_arguments(args):
    # Reference selection changes the plan, not an individual measured request.
    excluded = {'prepare_only', 'plan_only', 'dataset_cache', 'startup_timeout', 'request_timeout',
                'follow_logs', 'log_lines', 'arena_fits_from', 'target_serial_reference'}
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
            if key not in excluded and not key.startswith('_') and not (key in ('reuse_prefill', 'cohort_references') and not value)
            and not (key == 'configured_slots' and value is None)
            and not (key == 'ctx_checkpoints' and value is None)
            and not (key == 'cohort_admission' and value == 'pinned')}


def measurement_protocol(args):
    if getattr(args, 'cohort_admission', 'pinned') == 'atomic':
        return 'oceanus-swe-prefix-atomic-v3'
    return 'oceanus-swe-prefix-v2' if args.reuse_prefill else 'oceanus-swe-slots-v1'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def finder():
    global _finder
    if _finder is None:
        spec = importlib.util.spec_from_file_location('swe_arena_finder', ROOT / 'find-max-arena.py')
        assert spec is not None and spec.loader is not None
        _finder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_finder)
    return _finder


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--model-draft', type=Path, help='DFlash draft GGUF; not used by MTP')
    parser.add_argument('--mtp-model-draft', type=Path, help='external MTP assistant, if the model needs one; omit for embedded MTP')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=['dflash-k4v'])
    parser.add_argument('--mtp-length', type=int, choices=range(1, 4), default=3)
    parser.add_argument('--dflash-length', type=int, choices=range(1, 8), default=7)
    parser.add_argument('--ngram-n', type=int, default=12)
    parser.add_argument('--ngram-m', type=int, choices=range(1, 8), default=7)
    parser.add_argument('--ngram-min-hits', type=int, default=1)
    parser.add_argument('--recurrent-rollback', choices=('ram', 'vram', 'compact'))
    parser.add_argument('--cache-type-k', choices=KV_TYPES, default='q8_0')
    parser.add_argument('--cache-type-v', choices=KV_TYPES, default='q4_0')
    parser.add_argument('--slots', type=int, choices=range(1, 5), nargs='+', default=[1, 2, 3, 4])
    parser.add_argument('--configured-slots', type=int, choices=range(1, 5), help='fixed server capacity, at least every selected --slots count; omit to configure each selected count separately')
    parser.add_argument('--context-size', type=int, default=262144, help='combined active context budget, in tokens')
    parser.add_argument('--context-step', type=int, default=8192, help='history increment per slot, not aggregate increment')
    parser.add_argument('--max-history', type=int, help='maximum nominal per-slot history; default: context-size')
    parser.add_argument('--decode-tokens', type=int, default=512)
    parser.add_argument('--window-start', type=int, default=32)
    parser.add_argument('--window-end', type=int, help='default: decode-tokens minus 32')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--ubatch-size', type=int, default=256)
    parser.add_argument('--ctx-checkpoints', type=int, help='maximum context checkpoints per slot; omit to use the server default')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--cpu-affinity', help='optional Linux CPU list, for example 0,2,4,6')
    parser.add_argument('--gpu', help='CUDA_VISIBLE_DEVICES selector; omit to retain the caller selection')
    parser.add_argument('--arena-mib', type=int, help='fixed arena override; omit to fit every mode/slot count')
    parser.add_argument('--initial-arena-mib', type=int, default=2240)
    parser.add_argument('--arena-reserve-mib', type=int, default=16, help='VRAM left for CUDA graphs after the final fitted maximum (default: 16 MiB; 0 reproduces earlier sweeps)')
    parser.add_argument('--arena-fits-from', type=Path, help='reuse compatible fits from an earlier sweep directory')
    parser.add_argument('--reuse-prefill', action='store_true', help='grow SWE prefixes with one persistent server per mode/slot count')
    parser.add_argument('--cohort-admission', choices=('pinned', 'atomic'), default='pinned', help='persistent prefix requests: concurrent pinned requests or one vector-prompt submission')
    parser.add_argument('--cohort-references', action='store_true', help='measure A/B/C/D serial references at matching per-request and aggregate histories; cap endpoints to natural token availability')
    parser.add_argument('--target-serial-reference', choices=('cohort', 'ab'), default='cohort', help='with --cohort-references, use ab to share the measured A/B serial mean across target-only cohorts; speculative references remain cohort-matched')
    parser.add_argument('--dataset-cache', type=Path, default=Path('swe-dataset-cache'))
    parser.add_argument('--output', type=Path, default=Path('swe-context-sweep'))
    parser.add_argument('--prepare-only', action='store_true', help='download/select/render histories, without fitting or measured requests')
    parser.add_argument('--plan-only', action='store_true', help='show the case grid without loading models or downloading data')
    parser.add_argument('--startup-timeout', type=float, default=300)
    parser.add_argument('--request-timeout', type=float, default=3600)
    parser.add_argument('--label', help='plot model label; default: GGUF filename')
    parser.add_argument('--follow-logs', action='store_true', help='follow server logs across attempts; requires only --output')
    parser.add_argument('--log-lines', type=int, default=30, help='initial tail length with --follow-logs')
    args = parser.parse_args(argv)
    if args.follow_logs:
        if args.log_lines < 0:
            parser.error('--log-lines must be nonnegative')
        return args
    if args.server is None or args.model is None:
        parser.error('provide --server and --model')
    args.max_history = args.max_history or args.context_size
    args.window_end = args.window_end if args.window_end is not None else args.decode_tokens - 32
    if len(set(args.modes)) != len(args.modes) or len(set(args.slots)) != len(args.slots):
        parser.error('modes and slot counts must be distinct')
    if args.configured_slots is not None and args.configured_slots < max(args.slots):
        parser.error('--configured-slots must cover every selected --slots count')
    if args.target_serial_reference != 'cohort' and not args.cohort_references:
        parser.error('--target-serial-reference requires --cohort-references')
    if args.cohort_admission == 'atomic' and not args.reuse_prefill:
        parser.error('--cohort-admission atomic requires --reuse-prefill')
    if args.ctx_checkpoints is not None and not 0 <= args.ctx_checkpoints <= 2**31 - 1:
        parser.error('context checkpoint count must be within 0-2147483647')
    if not 512 <= args.context_size <= 262144 or not 1 <= args.context_step <= args.max_history <= args.context_size:
        parser.error('invalid context grid; supported combined budget: 512-262144 tokens')
    if not 1 <= args.window_start < args.window_end <= args.decode_tokens or args.decode_tokens + 16 >= args.context_size:
        parser.error('invalid output length or middle-token window')
    if not 1 <= args.batch_size <= 2**31 - 1 or not 1 <= args.ubatch_size <= args.batch_size or args.threads < 1:
        parser.error('invalid batch, microbatch, or thread count')
    if args.initial_arena_mib < 1 or args.arena_reserve_mib < 0 or args.arena_mib is not None and args.arena_mib < 1:
        parser.error('invalid arena configuration')
    if args.arena_mib is not None and args.arena_fits_from:
        parser.error('choose a fixed arena or reused fits, not both')
    if args.ngram_n < 1 or args.ngram_min_hits < 1:
        parser.error('ngram lengths and minimum hits must be positive')
    if not all(math.isfinite(value) and value > 0 for value in (args.startup_timeout, args.request_timeout)):
        parser.error('timeouts must be positive and finite')
    if any(mode != 'target' for mode in args.modes) and args.recurrent_rollback is None:
        parser.error('select --recurrent-rollback ram, vram, or compact explicitly for speculative runs')
    if any(mode.startswith('dflash') for mode in args.modes) and args.model_draft is None:
        parser.error('DFlash requires --model-draft')
    if args.cpu_affinity and (not hasattr(os, 'sched_setaffinity') or not re.fullmatch(r'\d+(,\d+)*', args.cpu_affinity)):
        parser.error('--cpu-affinity needs a comma-separated Linux CPU list')
    return args


def make_plan(args, banks=None):
    cases, points = {}, []
    reserve = args.decode_tokens + 16
    cohort_references = args.cohort_references
    labels_needed = list('ABCD'[:max(2, max(args.slots))])
    natural_limit = min(len(banks.get(label, [])) for label in labels_needed) if cohort_references and banks is not None else None
    if natural_limit is not None and natural_limit < max(args.slots) * args.context_step:
        raise ValueError('insufficient natural history for the first cohort context point')

    def cohort_serial(mode, labels, history):
        refs = []
        for label in labels:
            key = f'{mode}-ref-h{history}-{label}'
            cases.setdefault(key, {'id': key, 'mode': mode, 'slots': 1, 'point_tokens': history,
                                   'labels': [label], 'history_tokens': history})
            refs.append(key)
        return refs

    for n in sorted(args.slots):
        last = min(args.max_history, args.context_size // n)
        if natural_limit is not None:
            last = min(last, ((natural_limit // n + args.context_step - 1) // args.context_step) * args.context_step)
        grid = range(args.context_step, last + 1, args.context_step)
        if not grid:
            raise ValueError(f'no context points for {n} slots; reduce --context-step or select fewer slots')
        for point in grid:
            history = min(point, args.context_size // n - reserve)
            if natural_limit is not None:
                history = min(history, natural_limit // n)
            if history < 1:
                raise ValueError('context budget leaves no history for the requested outputs')
            for mode in args.modes:
                labels = list('ABCD'[:max(2, n)])
                if cohort_references:
                    serial_labels = ['A', 'B'] if mode == 'target' and args.target_serial_reference == 'ab' else labels
                    refs = cohort_serial(mode, serial_labels, history)
                    aggregate_refs = cohort_serial(mode, serial_labels, n * history)
                else:
                    refs = []
                    for label in labels:
                        suffix = '' if history == min(point, args.context_size - reserve) else '-h' + str(history)
                        key = f'{mode}-h{point}-{label}' + suffix
                        cases.setdefault(key, {'id': key, 'mode': mode, 'slots': 1, 'point_tokens': point,
                                               'labels': [label], 'history_tokens': history})
                        refs.append(key)
                key = f'{mode}-h{point}-' + ''.join(labels)
                if n > 1:
                    cases[key] = {'id': key, 'mode': mode, 'slots': n, 'point_tokens': point,
                                  'labels': labels, 'history_tokens': history}
                points.append({'id': f'{mode}-{point}-n{n}', 'mode': mode, 'slots': n, 'point_tokens': point,
                               'history_tokens': history, 'serial': refs, 'parallel': key if n > 1 else None})
                if cohort_references:
                    points[-1]['aggregate_serial'] = aggregate_refs
    singles = {key for point in points if point['slots'] == 1 for key in point['serial']}
    endpoints = [point for point in points if point['point_tokens'] == max(
        value['point_tokens'] for value in points if value['slots'] == point['slots'])]
    order, seen = [], set()
    for point in endpoints + sorted(points, key=lambda value: (value['point_tokens'], args.modes.index(value['mode']), value['slots'])):
        for key in point['serial'] + point.get('aggregate_serial', []) + ([point['parallel']] if point['parallel'] else []):
            if key not in seen and (cohort_references or cases[key]['slots'] > 1 or key in singles):
                seen.add(key)
                order.append(cases[key])
    if not order:
        raise ValueError('context grid contains no cases')
    if args.reuse_prefill:
        order.sort(key=lambda case: (args.modes.index(case['mode']), case['slots'], tuple(case['labels']), case['history_tokens']))
    result = {'cases': order, 'points': points, 'context_size': args.context_size,
              'context_step_per_slot': args.context_step, 'outputs': args.decode_tokens, 'reserve_per_slot': reserve}
    if cohort_references:
        result['natural_history_limit'] = natural_limit
        if args.target_serial_reference != 'cohort':
            result['target_serial_reference'] = args.target_serial_reference
    return result


def validate_banks(plan, banks):
    for case in plan['cases']:
        for label in case['labels']:
            if len(banks.get(label, [])) < case['history_tokens']:
                raise ValueError(f"insufficient natural history for {label} in {case['id']}; reduce --max-history or context")


def case_groups(plan):
    groups = []
    for case in plan['cases']:
        if not groups or (groups[-1][0]['mode'], groups[-1][0]['slots']) != (case['mode'], case['slots']):
            groups.append([])
        groups[-1].append(case)
    return groups


def generation_boundary(tokens, without_generation):
    length = len(without_generation)
    if tokens[:length] != without_generation or not 1 <= len(tokens) - length <= 128:
        raise ValueError('native generation boundary is not a short appended token prefix')
    return tokens[length:]


def case_prompts(args, case, banks, boundaries=None):
    prompts = []
    for label in case['labels']:
        history = case['history_tokens']
        if args.reuse_prefill:
            boundary = (boundaries or {}).get(label, [])
            if not boundary or history <= len(boundary):
                raise ValueError('history is shorter than the native generation boundary')
            prompt = banks[label][:history - len(boundary)] + boundary
        else:
            prompt = banks[label][-history:]
        if len(prompt) != history:
            raise ValueError('insufficient natural prompt history')
        prompts.append(prompt)
    return prompts


def stream_pinned_cohort(url, prompts, payload, timeout):
    def complete(slot):
        body = dict(payload, prompt=prompts[slot], id_slot=slot, cache_prompt=True)
        rows = stream_completions(url, body, 1, timeout)
        if len(rows) != 1 or rows[0]['id_slot'] != slot:
            raise ValueError('server did not honor the pinned cohort slot')
        rows[0]['prompt_tokens_sha256'] = hashlib.sha256(canonical(body['prompt'])).hexdigest()
        rows[0]['requested_slot'] = slot
        return rows[0]
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        rows = list(pool.map(complete, range(len(prompts))))
    window = decode_window(rows)
    for row in rows:
        row['common_decode_window'] = window
    return rows


def stream_prefix_cohort(args, url, prompts, payload, timeout):
    if getattr(args, 'cohort_admission', 'pinned') == 'pinned':
        return stream_pinned_cohort(url, prompts, payload, timeout)
    body = dict(payload, prompt=prompts[0] if len(prompts) == 1 else prompts)
    rows = stream_completions(url, body, len(prompts), timeout)
    if len(rows) != len(prompts):
        raise ValueError('atomic admission returned a different cohort size')
    for prompt, row in zip(prompts, rows):
        row['prompt_tokens_sha256'] = hashlib.sha256(canonical(prompt)).hexdigest()
    return rows


def make_prefix(row, assistant_index):
    messages = row.get('messages')
    if (not isinstance(messages, list) or not 2 <= len(messages) <= 4096
            or type(assistant_index) is not int or not 2 <= assistant_index < len(messages)
            or messages[assistant_index].get('role') != 'assistant'
            or messages[assistant_index - 1].get('role') not in ('user', 'tool')):
        raise ValueError('expected a prefix immediately before the selected assistant turn')
    result = []
    for source in messages[:assistant_index]:
        if not isinstance(source, dict) or source.get('role') not in ('system', 'user', 'assistant', 'tool'):
            raise ValueError('invalid historical message')
        message = {'role': source['role']}
        for name in ('content', 'reasoning_content', 'tool_call_id', 'name'):
            value = source.get(name)
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError('historical message fields must be strings')
                message[name] = value
        calls = source.get('tool_calls')
        if calls is not None:
            if not isinstance(calls, list) or len(calls) > 128:
                raise ValueError('invalid historical calls')
            for call in calls:
                function = call.get('function', {})
                if call.get('type') != 'function' or not isinstance(function.get('name'), str):
                    raise ValueError('invalid historical function')
                if not isinstance(json.loads(function['arguments']), dict):
                    raise ValueError('historical arguments must be a JSON object')
            if calls:
                message['tool_calls'] = [{key: copy.deepcopy(value) for key, value in call.items() if value is not None} for call in calls]
        message.setdefault('content', '')
        result.append(message)
    tools = row.get('tools', [])
    if not isinstance(tools, list) or len(tools) > 128:
        raise ValueError('invalid source tools')
    parsed = []
    for value in tools:
        tool = json.loads(value)
        function = tool.get('function', {})
        if tool.get('type') != 'function' or not isinstance(function.get('name'), str) or not isinstance(function.get('parameters'), dict):
            raise ValueError('invalid source tool definition')
        parsed.append(tool)
    request = {'messages': result, 'tools': parsed, 'chat_template_kwargs': {'enable_thinking': True},
               'parallel_tool_calls': True, 'tool_choice': 'auto'}
    if len(canonical(request)) > MAX_BYTES:
        raise ValueError('historical prefix exceeds eight MiB')
    return request


def download_shard(name, shard, cache):
    cache.mkdir(parents=True, exist_ok=True)
    filelock = importlib.import_module('filelock')
    with filelock.FileLock(str(cache / (name + '.lock'))):
        return _download_shard(name, shard, cache)


def _download_shard(name, shard, cache):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (name + '-' + Path(shard['path']).name)
    if target.exists():
        if target.stat().st_size != shard['bytes'] or digest(target) != shard['sha256']:
            raise ValueError(f'cached dataset checksum mismatch: {target}')
        return target
    url = f'https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/' + shard['path']
    partial = target.with_suffix(target.suffix + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset >= shard['bytes']:
        if offset == shard['bytes'] and digest(partial) == shard['sha256']:
            partial.replace(target)
            return target
        raise ValueError(f'invalid partial dataset checksum; remove {partial} before resuming')
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    log(f'Download {name}: {url}')
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        resumed = offset and getattr(response, 'status', 200) == 206
        if resumed and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
            raise ValueError('dataset download returned an incompatible byte range')
        total = offset if resumed else 0
        with partial.open('ab' if resumed else 'wb') as output:
            while True:
                chunk = response.read(4 * 1048576)
                if not chunk:
                    break
                total += len(chunk)
                if total > shard['bytes']:
                    raise ValueError('dataset download exceeds its pinned size')
                output.write(chunk)
    if partial.stat().st_size != shard['bytes'] or digest(partial) != shard['sha256']:
        raise ValueError('downloaded dataset checksum mismatch')
    partial.replace(target)
    return target


def select_histories(cache):
    try:
        parquet = importlib.import_module('pyarrow.parquet')
    except ImportError as error:
        raise RuntimeError('Install benchmarks/requirements-swe-sweep.txt before downloading the dataset') from error
    paths = {name: download_shard(name, spec, cache) for name, spec in SHARDS.items()}
    requests = {}
    for name, path in paths.items():
        selected = {row['row']: row for row in HISTORIES if row['shard'] == name}
        source = parquet.ParquetFile(path)
        for index, batch in enumerate(source.iter_batches(batch_size=1,
                                                          columns=['instance_id', 'repo', 'trajectory_id', 'messages', 'tools'], use_threads=False)):
            if index not in selected:
                continue
            spec = selected[index]
            row = batch.to_pylist()[0]
            if any(row[key] != spec[key] for key in ('instance_id', 'repo', 'trajectory_id')):
                raise ValueError(f"pinned dataset row identity changed: {spec['label']}")
            request = make_prefix(row, spec['assistant'])
            if hashlib.sha256(canonical(request)).hexdigest() != spec['request_sha256']:
                raise ValueError(f"pinned historical prefix changed: {spec['label']}")
            requests[spec['label']] = request
            if len(requests) == 4 or index == max(selected):
                break
    if set(requests) != set('ABCD'):
        raise ValueError('the four pinned histories were not found')
    return requests


def depth(args, mode):
    return 0 if mode == 'target' else args.mtp_length if mode == 'mtp' else args.dflash_length


def server_slots(args, selected):
    return getattr(args, 'configured_slots', None) or selected


def server_command(args, mode, slots, arena, port):
    command = [str(args.server), '--model', str(args.model), '--ctx-size', str(args.context_size),
               '--batch-size', str(args.batch_size), '--ubatch-size', str(args.ubatch_size), '--parallel', str(server_slots(args, slots)),
               '--n-gpu-layers', '999', '--flash-attn', 'on', '--cache-type-k', args.cache_type_k,
               '--cache-type-v', args.cache_type_v, '--shared-device-memory-mib', str(arena), '--fit', 'off',
               '--spec-type', MODES[mode], '--host', '127.0.0.1', '--port', str(port), '--offline',
               '--no-context-shift', '--cache-ram', '0', '--no-warmup', '--no-webui', '--no-mmproj',
               '--threads', str(args.threads), '--threads-batch', str(args.threads), '-lv', '3']
    if server_slots(args, slots) > 1:
        command.append('--kv-unified')
    if getattr(args, 'ctx_checkpoints', None) is not None:
        command += ['--ctx-checkpoints', str(args.ctx_checkpoints)]
    if args.reuse_prefill:
        command += ['--slots', '--slot-save-path', str(args.output / 'slot-actions')]
    if args.recurrent_rollback:
        command += ['--recurrent-rollback', args.recurrent_rollback]
    if mode != 'target':
        command += ['--spec-draft-n-max', str(depth(args, mode)), '--spec-draft-n-min', '0', '--spec-draft-p-min', '0']
    draft = args.mtp_model_draft if mode == 'mtp' else args.model_draft if mode.startswith('dflash') else None
    if draft:
        command += ['--model-draft', str(draft), '--spec-draft-ngl', '999']
    if mode == 'dflash-k4v':
        command += ['--spec-ngram-map-k4v-size-n', str(args.ngram_n), '--spec-ngram-map-k4v-size-m', str(args.ngram_m),
                    '--spec-ngram-map-k4v-min-hits', str(args.ngram_min_hits)]
    return command


def completed_case(folder, identity):
    marker = folder / 'complete.json'
    if not marker.exists():
        return None
    record = json.loads(marker.read_text(encoding='utf-8'))
    if record['identity'] != identity:
        raise ValueError('completed sample identity differs from requested configuration')
    if digest(folder / 'streams.json') != record['streams_sha256']:
        raise ValueError('completed sample data was modified: hash mismatch')
    return record


def free_port():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        return listener.getsockname()[1]


@contextmanager
def server_process(args, command, folder, env=None):
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'command.json', command)
    environment = env if env is not None else finder().environment(args.server)
    port = int(command[command.index('--port') + 1])
    url = f'http://127.0.0.1:{port}'
    with (folder / 'server.log').open('wb') as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=environment,
                                   start_new_session=os.name != 'nt')
        try:
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited with {process.returncode}; see {folder / 'server.log'}")
                try:
                    if request_json(url + '/health', timeout=5).get('status') == 'ok':
                        break
                except RuntimeError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"server startup timed out; see {folder / 'server.log'}")
                time.sleep(.2)
            yield url
        finally:
            if process.poll() is None:
                if os.name == 'nt':
                    process.terminate()
                else:
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if os.name == 'nt':
                        process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=30)


def runtime_identity(server):
    paths = {server.resolve(), *server.parent.glob('*.so*'), *server.parent.glob('*.dll'), *server.parent.glob('*.dylib')}
    return {str(path.resolve()): digest(path) for path in sorted(paths) if path.is_file()}


def hardware_identity():
    info = {'platform': platform.platform(), 'machine': platform.machine(), 'processor': platform.processor(),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,uuid,memory.total,driver_version',
                                 '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=10)
        info['nvidia_devices'] = result.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        info['nvidia_devices'] = []
    return info


def prepare_boundaries(args, directory, banks, manifest):
    if not args.reuse_prefill:
        return manifest
    if 'generation_boundaries' not in manifest:
        command = json.loads((directory / 'renderer/command.json').read_text(encoding='utf-8'))
        command[0] = str(args.server)
        command[command.index('--model') + 1] = str(args.model)
        command[command.index('--port') + 1] = str(free_port())
        env = finder().environment(args.server)
        env['CUDA_VISIBLE_DEVICES'] = ''
        boundaries = {}
        marker = 'OCEANUS_RENDER_BOUNDARY_21b88d8c'
        with server_process(args, command, directory / 'boundary-renderer', env) as url:
            for label in banks:
                request = json.loads((directory / f'request-{label}.json').read_text(encoding='utf-8'))
                request['messages'] = [{'role': 'user', 'content': marker}]
                rendered = request_json(url + '/apply-template', request, timeout=args.request_timeout)['prompt']
                if not isinstance(rendered, str) or rendered.count(marker) != 1:
                    raise ValueError('native template did not preserve the boundary marker')
                prefix = rendered[:rendered.index(marker) + len(marker)]
                ids = []
                for text in (rendered, prefix):
                    ids.append(request_json(url + '/tokenize', {'content': text, 'add_special': False, 'parse_special': True},
                                            timeout=args.request_timeout)['tokens'])
                boundary = generation_boundary(*ids)
                boundaries[label] = {'tokens': boundary, 'sha256': hashlib.sha256(canonical(boundary)).hexdigest()}
        manifest['generation_boundaries'] = boundaries
        write_json(directory / 'manifest.json', manifest)
    for label in banks:
        record = manifest['generation_boundaries'][label]
        boundary = record['tokens']
        if not 1 <= len(boundary) <= 128 or any(type(token) is not int or token < 0 for token in boundary):
            raise ValueError('invalid native generation boundary')
        if hashlib.sha256(canonical(boundary)).hexdigest() != record['sha256']:
            raise ValueError('native generation boundary checksum differs')
    return manifest


def prepare_inputs(args, identity):
    directory = args.output / 'inputs'
    directory.mkdir(exist_ok=True)
    key = {'runtime': identity['runtime'], 'model_sha256': identity['models']['target']['sha256'],
           'dataset': DATASET, 'revision': DATASET_REVISION, 'histories': HISTORIES,
           'thinking': True, 'reasoning_format': 'deepseek', 'add_special': False, 'parse_special': True}
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['identity'] != key:
            raise ValueError('prepared inputs belong to a different model, runtime, or dataset')
        banks = {}
        for label, record in manifest['tokens'].items():
            path = directory / f'tokens-{label}.json'
            if digest(path) != record['sha256']:
                raise ValueError('prepared token bank was modified: ' + label)
            if key['model_sha256'] == PUBLISHED_MODEL_SHA256 and record['sha256'] != PUBLISHED_TOKEN_SHA256[label]:
                raise ValueError('native rendering differs from the published Qwen inputs: ' + label)
            banks[label] = json.loads(path.read_text(encoding='utf-8'))
        return banks, prepare_boundaries(args, directory, banks, manifest)
    requests = select_histories(args.dataset_cache)
    for label, request in requests.items():
        (directory / f'request-{label}.json').write_bytes(canonical(request))
    port = free_port()
    command = [str(args.server), '--model', str(args.model), '--n-gpu-layers', '0', '--ctx-size', '512',
               '--batch-size', '32', '--ubatch-size', '32', '--parallel', '1', '--spec-type', 'none',
               '--no-mmproj', '--no-warmup', '--no-webui', '--fit', 'off', '--cache-ram', '0', '--offline',
               '--threads', str(args.threads), '--threads-batch', str(args.threads), '--jinja',
               '--reasoning', 'on', '--reasoning-format', 'deepseek', '--host', '127.0.0.1', '--port', str(port), '-lv', '3']
    env = finder().environment(args.server)
    env['CUDA_VISIBLE_DEVICES'] = ''
    banks, tokens = {}, {}
    log('Render the four histories using the selected model, on CPU; no inference requests.')
    with server_process(args, command, directory / 'renderer', env) as url:
        for label in 'ABCD':
            rendered = request_json(url + '/apply-template', requests[label], timeout=args.request_timeout)['prompt']
            if not isinstance(rendered, str):
                raise ValueError('native apply-template must return a text prompt')
            ids = request_json(url + '/tokenize', {'content': rendered, 'add_special': False, 'parse_special': True},
                               timeout=args.request_timeout)['tokens']
            if not isinstance(ids, list) or not ids or any(type(token) is not int or not 0 <= token <= 2**31 - 1 for token in ids):
                raise ValueError('invalid native tokenizer output')
            (directory / f'prompt-{label}.txt').write_bytes(rendered.encode('utf-8'))
            path = directory / f'tokens-{label}.json'
            path.write_bytes(canonical(ids))
            tokens[label] = {'count': len(ids), 'sha256': digest(path),
                             'prompt_sha256': hashlib.sha256(rendered.encode('utf-8')).hexdigest()}
            if key['model_sha256'] == PUBLISHED_MODEL_SHA256 and tokens[label]['sha256'] != PUBLISHED_TOKEN_SHA256[label]:
                raise ValueError('native rendering differs from the published Qwen inputs: ' + label)
            banks[label] = ids
            log(f'Rendered {label}: {len(ids)} native tokens')
    manifest = {'identity': key, 'license': 'CC-BY-4.0', 'tokens': tokens}
    write_json(manifest_path, manifest)
    return banks, prepare_boundaries(args, directory, banks, manifest)


def reused_fit(args, mode, slots):
    if not args.arena_fits_from:
        return None
    source = args.arena_fits_from
    path = source / 'fits' / f'{mode}-n{slots}' / 'result.json'
    if not path.exists():
        return None
    previous = json.loads((source / 'identity.json').read_text(encoding='utf-8'))
    current = args._run_identity
    for key in ('runtime', 'hardware', 'backend_environment'):
        if previous[key] != current[key]:
            raise ValueError('reused arena runtime/hardware configuration differs: ' + key)
    models = ['target'] + (['dflash'] if mode.startswith('dflash') else ['mtp'] if 'mtp' in current['models'] and mode == 'mtp' else [])
    for model in models:
        if previous['models'].get(model) != current['models'].get(model):
            raise ValueError('reused arena model configuration differs: ' + model)
    keys = ['context_size', 'batch_size', 'ubatch_size', 'cache_type_k', 'cache_type_v', 'recurrent_rollback',
            'threads', 'cpu_affinity', 'gpu', 'configured_slots', 'ctx_checkpoints']
    if mode == 'mtp':
        keys.append('mtp_length')
    if mode.startswith('dflash'):
        keys.append('dflash_length')
    if mode == 'dflash-k4v':
        keys.extend(['ngram_n', 'ngram_m', 'ngram_min_hits'])
    for key in keys:
        if previous['arguments'].get(key) != current['arguments'].get(key):
            raise ValueError('reused arena configuration differs: ' + key)
    if previous['arguments'].get('cohort_admission', 'pinned') != getattr(args, 'cohort_admission', 'pinned'):
        raise ValueError('reused arena cohort admission differs')
    return path


def prefix_probe_histories(args, mode, slots):
    count = 4 if mode == 'dflash-k4v' else 2
    limit = min(args.max_history, args.context_size // slots - min(512, args.decode_tokens) - 16)
    span = min(8192, max(1, limit // count))
    return [span * n for n in range(1, count + 1)]


def prefix_fit_fingerprint(args, mode, slots):
    keys = ('context_size', 'batch_size', 'ubatch_size', 'cache_type_k', 'cache_type_v', 'recurrent_rollback',
            'threads', 'cpu_affinity', 'gpu', 'mtp_length', 'dflash_length', 'ngram_n', 'ngram_m', 'ngram_min_hits')
    value = {'profile': 'native-swe-prefix-v2', 'mode': mode, 'slots': slots,
             'histories': prefix_probe_histories(args, mode, slots), 'outputs': min(512, args.decode_tokens),
             'settings': {key: getattr(args, key) for key in keys},
             'runtime': args._run_identity['runtime'], 'models': args._run_identity['models'],
             'hardware': args._run_identity['hardware'], 'environment': args._run_identity['backend_environment'],
             'inputs': args._fit_inputs}
    if getattr(args, 'configured_slots', None) is not None:
        value['settings']['configured_slots'] = args.configured_slots
    if getattr(args, 'cohort_admission', 'pinned') == 'atomic':
        value['settings']['cohort_admission'] = 'atomic'
    if getattr(args, 'ctx_checkpoints', None) is not None:
        value['settings']['ctx_checkpoints'] = args.ctx_checkpoints
    return hashlib.sha256(canonical(value)).hexdigest()


def prefix_benchmark_proof(args, mode, slots, arena):
    histories = prefix_probe_histories(args, mode, slots)
    cohorts = [('A',), ('B',)] if slots == 1 else [tuple('ABCD'[:slots])]
    found = {labels: [] for labels in cohorts}
    for path in (args.output / 'cases').glob('*/complete.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        case = record['score']['case']
        labels = tuple(case['labels'])
        if (case['mode'] != mode or case['slots'] != slots or labels not in found or record['arena_mib'] != arena
                or record['identity']['run'] != args._run_identity or case['history_tokens'] < histories[0]):
            continue
        if completed_case(path.parent, record['identity']):
            found[labels].append(record)
    evidence = []
    for records in found.values():
        records.sort(key=lambda item: item['score']['case']['history_tokens'])
        windows = (records[n:n + len(histories)] for n in range(len(records) - len(histories) + 1))
        proof = next((window for window in windows
                      if window[-1]['score']['case']['history_tokens'] >= histories[-1]
                      and all(record.get('server_session') == window[0].get('server_session')
                              and record.get('cache_min', 0) > 0 for record in window[1:])), None)
        if not proof:
            return None
        evidence.extend({'case': record['score']['case']['id'], 'streams_sha256': record['streams_sha256']} for record in proof)
    return evidence


def prefix_arena_probe(args, mode, slots, candidate, fingerprint):
    directory = args.output / 'fits' / f'{mode}-n{slots}' / 'prefix-probes' / f'arena-{candidate}'
    result_path = directory / 'result.json'
    if result_path.exists():
        saved = json.loads(result_path.read_text(encoding='utf-8'))
        if saved['fingerprint'] == fingerprint:
            return saved
    if directory.exists():
        directory.rename(directory.with_name(directory.name + '-superseded-' + str(time.time_ns())))
    probe = copy.copy(args)
    probe.output = directory
    probe.output.mkdir(parents=True, exist_ok=True)
    probe.decode_tokens = min(512, args.decode_tokens)
    probe.window_start, probe.window_end = 1, probe.decode_tokens - 1
    histories = prefix_probe_histories(args, mode, slots)
    boundaries = {label: record['tokens'] for label, record in args._fit_inputs['generation_boundaries'].items()}
    cohorts = [['A'], ['B']] if slots == 1 else [list('ABCD'[:slots])]
    observations, failure = [], None
    log(f'Qualify prefix arena: {mode}, {slots} slots, {candidate} MiB, {histories} history')
    try:
        with persistent_server(probe, mode, slots, candidate, boundaries) as session:
            for labels in cohorts:
                for history in histories:
                    case = {'id': f'{mode}-h{history}-' + ''.join(labels), 'mode': mode, 'slots': slots,
                            'point_tokens': history, 'labels': labels, 'history_tokens': history}
                    identity = {'prefix_probe': fingerprint, 'candidate_mib': candidate, 'case': case}
                    observations.append(run_case(probe, case, args._fit_banks, candidate, identity, session))
    except (RuntimeError, ValueError, TimeoutError) as error:
        failure = error
    text = '\n'.join(path.read_text(encoding='utf-8', errors='replace')
                     for path in directory.glob('sessions/*/attempt-*/server.log'))
    if failure:
        sizing = finder().SWEEP
        if re.search(r'illegal memory access|misaligned address|device-side assert|unspecified launch failure', text, re.I):
            raise RuntimeError('device fault during prefix qualification: ' + str(directory)) from failure
        minimum = sizing.arena_minimum_mib(text)
        if minimum is not None:
            raise sizing.ArenaTooSmallError(minimum) from failure
        if not sizing.is_arena_capacity_failure(text):
            raise RuntimeError(f'unclassified prefix qualification failure: {failure}; see {directory}') from failure
    result = {'fingerprint': fingerprint, 'arena_mib': candidate, 'fits': failure is None,
              'error': repr(failure) if failure else None, 'observations': observations, 'directory': str(directory)}
    write_json(result_path, result)
    return result


def qualify_prefix_arena(args, mode, slots, report, directory):
    fingerprint = prefix_fit_fingerprint(args, mode, slots)
    proof = report.get('prefix_qualification', {})
    if proof.get('fingerprint') == fingerprint and proof.get('arena_mib') == report['arena_mib']:
        return report
    evidence = prefix_benchmark_proof(args, mode, slots, report['arena_mib'])
    if evidence:
        report['prefix_qualification'] = {'fingerprint': fingerprint, 'arena_mib': report['arena_mib'],
                                          'source': 'completed-benchmark-prefixes', 'evidence': evidence}
        write_json(directory / 'result.json', report)
        return report
    write_json(args.output / 'status.json', {'stage': 'fitting', 'mode': mode, 'slots': slots,
                                             'profile': 'native-swe-prefix-v2'})
    outcomes = {}

    def checked(candidate):
        if candidate not in outcomes:
            outcomes[candidate] = prefix_arena_probe(args, mode, slots, candidate, fingerprint)
        return outcomes[candidate]['fits']

    original = report['arena_mib']
    maximum = original if checked(original) else finder().SWEEP.find_max_arena_mib(original, checked)
    if maximum != original:
        if checked(maximum + 1):
            raise RuntimeError('prefix arena search did not establish the adjacent rejected size')
        write_json(directory / 'base-fit.json', report)
        report = dict(report, arena_mib=maximum, next_mib_rejected=maximum + 1,
                      base_arena_mib=original, base_selected_validation=report.get('selected_validation'),
                      selected_validation=outcomes[maximum],
                      scope='Combined base runtime probes and native growing-prefix requests at the configured context budget.')
    report['prefix_qualification'] = {'fingerprint': fingerprint, 'arena_mib': maximum,
                                      'source': 'native-swe-prefix-probe', 'validation': outcomes[maximum]}
    write_json(directory / 'result.json', report)
    return report


def fit_arena(args, mode, slots):
    if args.arena_mib is not None:
        return args.arena_mib
    directory = args.output / 'fits' / f'{mode}-n{slots}'
    result = directory / 'result.json'
    source = reused_fit(args, mode, slots)
    if source and not result.exists():
        write_json(result, json.loads(source.read_text(encoding='utf-8')))
        write_json(directory / 'reused-from.json', {'source': str(source), 'sha256': digest(source),
                                                    'identity_sha256': digest(args.arena_fits_from / 'identity.json')})
        log(f'Reuse 256K-compatible arena fit: {mode}, {slots} slots')
    if not result.exists():
        if directory.exists():
            saved = directory.with_name(directory.name + '-interrupted-' + str(time.time_ns()))
            directory.rename(saved)
            log('Retained incomplete resource fit: ' + str(saved))
        directory.mkdir(parents=True)
        # Fit the raw ceiling here; subtract the reserve after prefix qualification.
        argv = ['--server', str(args.server), '--model', str(args.model), '--parallel', str(server_slots(args, slots)),
                '--probe-selected', str(slots), '--context-size', str(args.context_size), '--probe-mode', 'preflight',
                '--decode-tokens', '16', '--batch-size', str(args.batch_size), '--ubatch-size', str(args.ubatch_size),
                '--cache-type-k', args.cache_type_k, '--cache-type-v', args.cache_type_v, '--spec-mode',
                'none' if mode == 'target' else mode, '--draft-length', str(depth(args, mode)),
                '--initial-arena-mib', str(args.initial_arena_mib), '--port', str(free_port()),
                '--arena-reserve-mib', '0',
                '--no-warmup', '--no-webui', '--verbosity', '4', '--output', str(directory)]
        draft = args.mtp_model_draft if mode == 'mtp' else args.model_draft if mode.startswith('dflash') else None
        if draft:
            argv += ['--model-draft', str(draft)]
        if args.recurrent_rollback:
            argv += ['--recurrent-rollback', args.recurrent_rollback]
        if getattr(args, 'ctx_checkpoints', None) is not None:
            argv += ['--ctx-checkpoints', str(args.ctx_checkpoints)]
        if mode == 'dflash-k4v':
            argv += ['--ngram-n', str(args.ngram_n), '--ngram-m', str(args.ngram_m), '--ngram-min-hits', str(args.ngram_min_hits)]
        log(f'Fit arena: {mode}, {slots} slots')
        write_json(args.output / 'status.json', {'stage': 'fitting', 'mode': mode, 'slots': slots})
        config = finder().arguments(argv)
        finder().fit(config)
    report = json.loads(result.read_text(encoding='utf-8'))
    if (report['context_size'] != args.context_size or report['context_semantics']['slots'] != server_slots(args, slots)
            or report['spec_mode'] != ('none' if mode == 'target' else mode)
            or report.get('ctx_checkpoints') != getattr(args, 'ctx_checkpoints', None)
            or report['next_mib_rejected'] != report['arena_mib'] + 1 or report['startup_warmup']):
        raise ValueError('incompatible or incomplete arena-fit report: ' + str(result))
    if server_slots(args, slots) > 1 and report['max_observed_text_decode_selection'] != slots:
        raise ValueError(f'{mode}: this hardware/runtime did not qualify {slots} simultaneous slots; select fewer --slots')
    if args.reuse_prefill:
        report = qualify_prefix_arena(args, mode, slots, report, directory)
    arena = report['arena_mib'] - args.arena_reserve_mib
    if arena <= 0:
        raise ValueError('arena reserve exceeds the fitted ceiling')
    selection = {
        'maximum_arena_mib': report['arena_mib'], 'reserve_mib': args.arena_reserve_mib, 'arena_mib': arena,
    }
    if getattr(args, 'configured_slots', None) is not None:
        selection.update(configured_slots=args.configured_slots, tested_selected_slots=slots)
    write_json(directory / 'selected-arena.json', selection)
    return arena


def score_case(args, case, rows, text, cache_min=0):
    n = case['slots']
    atomic = getattr(args, 'cohort_admission', 'pinned') == 'atomic'
    slots = [row['id_slot'] for row in rows]
    if (len(rows) != n or len(set(slots)) != n
            or any(type(slot) is not int or not 0 <= slot < server_slots(args, n) for slot in slots)
            or not atomic and set(slots) != set(range(n))):
        raise ValueError('completion streams did not use distinct requested slots')
    if atomic:
        prefill = re.findall(r'stream group bind: selected=(\d+) rows=\d+ phase=prefill', text)
        if server_slots(args, n) > 1 and (not prefill or set(map(int, prefill)) != {n} or 'stream prefill join:' in text):
            raise ValueError('atomic admission did not preserve the complete prefill cohort')
    for row in rows:
        timing = row['timings']
        cached = timing.get('cache_n', 0)
        history = timing.get('prompt_n', -1) + (cached if args.reuse_prefill else 0)
        if (len(row['tokens']) != args.decode_tokens or timing['predicted_n'] != args.decode_tokens
                or history != case['history_tokens'] or not args.reuse_prefill and cached != 0):
            raise ValueError('incomplete, cached, or context-truncated completion')
        if args.reuse_prefill and (type(cached) is not int or cached < cache_min or cached >= case['history_tokens']):
            raise ValueError('cached prefix reuse fell below the required checkpoint frontier')
        generated, accepted = timing.get('draft_n', 0), timing.get('draft_n_accepted', 0)
        if accepted < 0 or accepted > generated or (case['mode'] == 'target' and generated) or (case['mode'] != 'target' and generated <= 0):
            raise ValueError('speculative token counters do not match the selected mode')
        observed = set(row.get('generation_settings', {}).get('speculative.types', '').split(',')) - {'', 'none'}
        expected = set(MODES[case['mode']].split(',')) - {'none'}
        if observed != expected:
            raise ValueError('server completed the request with a different speculative mode')
    selected = []
    for line in text.splitlines():
        if 'stop processing:' in line:
            break
        match = re.search(r'stream group bind: selected=(\d+) rows=\d+ phase=decode', line)
        if match:
            selected.append(int(match[1]))
    if server_slots(args, n) > 1 and (not selected or set(selected) != {n}):
        raise ValueError(f"{case['id']}: decode used a different selection/subset; no {n}-slot rate is published")
    if re.search(r'CUDA error|CUBLAS_STATUS_ALLOC_FAILED|failed to process speculative batch|'
                 r'CUDA_ERROR_(?:OUT_OF_MEMORY|ILLEGAL_ADDRESS|MISALIGNED_ADDRESS|LAUNCH_FAILED|ASSERT)', text):
        raise ValueError('runtime error in completed server log')
    window = decode_window(rows, lower=args.window_start, upper=args.window_end)
    generated = sum(row['timings'].get('draft_n', 0) for row in rows)
    accepted = sum(row['timings'].get('draft_n_accepted', 0) for row in rows)
    return {'case': case, 'aggregate_context_tokens': n * case['history_tokens'],
            'decode_tps': window['tokens_per_second'], 'window': window,
            'draft_generated': generated, 'draft_accepted': accepted,
            'draft_acceptance': accepted / generated if generated else None}


@contextmanager
def persistent_server(args, mode, slots, arena, boundaries):
    (args.output / 'slot-actions').mkdir(parents=True, exist_ok=True)
    directory = args.output / 'sessions' / f'{mode}-n{slots}'
    attempt = 1
    while (directory / f'attempt-{attempt}').exists():
        attempt += 1
    folder = directory / f'attempt-{attempt}'
    command = server_command(args, mode, slots, arena, free_port())
    active = args.output / 'active-server.json'
    write_json(active, {'log': str(folder / 'server.log'), 'command': command})
    try:
        with server_process(args, command, folder) as url:
            props = request_json(url + '/props', timeout=args.request_timeout)
            yield {'url': url, 'command': command, 'folder': folder, 'props': props,
                   'boundaries': boundaries, 'labels': None, 'previous': {}}
    finally:
        active.unlink(missing_ok=True)


def session_log(session, offset):
    with (session['folder'] / 'server.log').open('rb') as stream:
        stream.seek(offset)
        return stream.read()


def wait_releases(session, offset, slots):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        text = session_log(session, offset).decode('utf-8', errors='replace')
        if len(re.findall(r'stop processing:', text)) >= slots:
            return
        if re.search(r'CUDA error|CUBLAS_STATUS_ALLOC_FAILED|failed to process speculative batch', text):
            raise RuntimeError('runtime failure while awaiting slot release')
        time.sleep(.05)
    raise TimeoutError('server did not log all completed slot releases')


def run_case(args, case, banks, arena, identity, session=None, replay_record=None):
    original = args.output / 'cases' / case['id']
    replay = replay_record is not None
    if replay:
        if session is None:
            raise ValueError('cache reconstruction requires a persistent server')
        if digest(original / 'streams.json') != replay_record['streams_sha256']:
            raise RuntimeError('cache reconstruction reference checksum differs: ' + case['id'])
        expected = json.loads((original / 'streams.json').read_text(encoding='utf-8'))
        directory = args.output / 'reconstructions' / session['folder'].parent.name / session['folder'].name / case['id']
    else:
        directory = original
    previous = None if replay else completed_case(directory, identity)
    if previous:
        return previous
    receipt = directory / 'streams-receipt.json'
    if not replay and receipt.exists():
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        if saved['identity'] != identity or digest(directory / 'streams.json') != saved['streams_sha256']:
            raise ValueError('retained raw sample identity or checksum differs')
        folder = Path(saved['artifact_directory'])
        rows = json.loads((directory / 'streams.json').read_text(encoding='utf-8'))
        score = score_case(args, case, rows, (folder / 'server.log').read_text(encoding='utf-8', errors='replace'),
                           cache_min=saved.get('cache_min', 0))
        record = dict(saved, score=score, arena_mib=arena)
        if args.reuse_prefill:
            shared = json.loads((folder / 'session.json').read_text(encoding='utf-8'))
            record.update(server_session=shared['directory'], cached_tokens=[row['timings']['cache_n'] for row in rows],
                          evaluated_tokens=[row['timings']['prompt_n'] for row in rows],
                          prompt_tokens_sha256=[row['prompt_tokens_sha256'] for row in rows])
        write_json(directory / 'complete.json', record)
        log('Recovered completed raw sample without another request: ' + case['id'])
        return record
    # Retain every failed attempt. A repeat command resumes only missing completed cases.
    attempt = 1
    folder = directory / f'attempt-{attempt}'
    while folder.exists():
        attempt += 1
        folder = directory / f'attempt-{attempt}'
    folder.mkdir(parents=True)
    command = session['command'] if session else server_command(args, case['mode'], case['slots'], arena, free_port())
    prompts = case_prompts(args, case, banks, session['boundaries'] if session else None)
    payload = {'prompt': prompts[0] if case['slots'] == 1 else prompts, 'n_predict': args.decode_tokens,
               'temperature': 0, 'top_k': 1, 'seed': 1234, 'ignore_eos': True, 'cache_prompt': args.reuse_prefill}
    action = 'Reconstruct (unscored)' if replay else 'Measure'
    log(f"{action} {case['id']}: {case['slots']} slots, {case['history_tokens']} history tokens each, arena {arena} MiB")
    cache_min = 0
    context = ExitStack()
    with context:
        if session:
            url, props = session['url'], session['props']
            if session['labels'] != case['labels']:
                if session['previous']:
                    for slot in session.get('cohort_slot_ids', range(case['slots'])):
                        request_json(url + f'/slots/{slot}?action=erase', {}, timeout=args.request_timeout)
                session['previous'].clear()
                session.pop('cohort_slot_ids', None)
                session['labels'] = case['labels']
            if session['previous']:
                cache_min = max(0, min(history - len(session['boundaries'][label]) - args.ubatch_size - 4
                                       for label, history in session['previous'].items()))
            offset = (session['folder'] / 'server.log').stat().st_size
            write_json(folder / 'command.json', command)
            write_json(folder / 'session.json', {'directory': str(session['folder']), 'log_start': offset, 'cache_min': cache_min})
        else:
            url = context.enter_context(server_process(args, command, folder))
            props = request_json(url + '/props', timeout=args.request_timeout)
        if props['total_slots'] != server_slots(args, case['slots']):
            raise ValueError('server reports an incompatible slot capacity')
        if server_slots(args, case['slots']) > 1 and props.get('stream_context_limits', {}).get('selected_group') != args.context_size:
            raise ValueError('server reports an incompatible combined context budget')
        write_json(folder / 'props.json', props)
        try:
            if session:
                rows = stream_prefix_cohort(args, url + '/completion', prompts, payload, args.request_timeout)
                wait_releases(session, offset, case['slots'])
            else:
                rows = stream_completions(url + '/completion', payload, case['slots'], args.request_timeout)
        finally:
            if session:
                (folder / 'server.log').write_bytes(session_log(session, offset))
        # Absolute monotonic timestamps are local evidence; rate uses only differences.
        write_json(directory / 'streams.json', rows)
        if session and getattr(args, 'cohort_admission', 'pinned') == 'atomic':
            slots = [row['id_slot'] for row in rows]
            if session.get('cohort_slot_ids', slots) != slots:
                raise ValueError('atomic cohort changed the dataset-to-slot mapping')
            session['cohort_slot_ids'] = slots
        if not replay:
            write_json(directory / 'streams-receipt.json', {'identity': identity,
                                                            'streams_sha256': digest(directory / 'streams.json'), 'artifact_directory': str(folder),
                                                            **({'cache_min': cache_min} if session else {})})
    text = (folder / 'server.log').read_text(encoding='utf-8', errors='replace')
    try:
        score = score_case(args, case, rows, text, cache_min=cache_min)
    except (ValueError, RuntimeError) as error:
        if replay:
            raise RuntimeError('cache reconstruction validation failed: ' + case['id']) from error
        raise
    if replay:
        assert session is not None
        exact = len(expected) == len(rows) and all(
            old['tokens'] == new['tokens']
            and old['prompt_tokens_sha256'] == new['prompt_tokens_sha256']
            and old['generation_settings'] == new['generation_settings']
            and old['id_slot'] == new['id_slot']
            and {key: value for key, value in old['timings'].items() if isinstance(value, int)}
            == {key: value for key, value in new['timings'].items() if isinstance(value, int)}
            for old, new in zip(expected, rows))
        write_json(directory / 'reconstruction.json', {
            'scope': 'Unscored cache reconstruction; original accepted timing and sample remain unchanged.',
            'identity': identity, 'reference_streams_sha256': replay_record['streams_sha256'],
            'reconstructed_streams_sha256': digest(directory / 'streams.json'), 'exact_tokens_and_work': exact})
        if not exact:
            raise RuntimeError('cache reconstruction differs from the completed sample: ' + case['id'])
        session['previous'] = {label: case['history_tokens'] for label in case['labels']}
        return replay_record
    record = {'identity': identity, 'score': score, 'streams_sha256': digest(directory / 'streams.json'),
              'artifact_directory': str(folder), 'arena_mib': arena}
    if session:
        record.update(cache_min=cache_min, server_session=str(session['folder']),
                      cached_tokens=[row['timings']['cache_n'] for row in rows],
                      evaluated_tokens=[row['timings']['prompt_n'] for row in rows],
                      prompt_tokens_sha256=[row['prompt_tokens_sha256'] for row in rows])
        session['previous'] = {label: case['history_tokens'] for label in case['labels']}
    write_json(directory / 'complete.json', record)
    return record


def measure_records(args, plan, banks, inputs, identity, arenas):
    groups = case_groups(plan) if args.reuse_prefill else [plan['cases']]
    for group in groups:
        mode, slots = group[0]['mode'], group[0]['slots']
        if args.reuse_prefill and str(slots) not in arenas[mode]:
            arenas[mode][str(slots)] = fit_arena(args, mode, slots)
            write_json(args.output / 'arenas.json', arenas)
        with ExitStack() as stack:
            session = None
            pending = []
            for case in group:
                arena = arenas[case['mode']][str(case['slots'])]
                case_identity = {'run': identity, 'case': case, 'arena_mib': arena, 'inputs': inputs['tokens']}
                if args.reuse_prefill:
                    case_identity['generation_boundaries'] = inputs['generation_boundaries']
                    directory = args.output / 'cases' / case['id']
                    completed = completed_case(directory, case_identity)
                    if not completed and (directory / 'streams-receipt.json').exists():
                        completed = run_case(args, case, banks, arena, case_identity)
                    if completed:
                        pending.append((case, case_identity, completed))
                        yield completed
                        continue
                    if session is None:
                        boundaries = {label: record['tokens'] for label, record in inputs['generation_boundaries'].items()}
                        session = stack.enter_context(persistent_server(args, mode, slots, arena, boundaries))
                    for prior_case, prior_identity, prior_record in pending:
                        write_json(args.output / 'status.json', {'stage': 'reconstructing', 'case': prior_case,
                                                                 'next_measurement': case})
                        log('Reconstruct cached trajectory, keeping original timing: ' + prior_case['id'])
                        run_case(args, prior_case, banks, arena, prior_identity, session, replay_record=prior_record)
                    pending.clear()
                status = {'stage': 'running', 'case': case,
                          'completed': sum((args.output / 'cases' / planned['id'] / 'complete.json').exists()
                                           for planned in plan['cases']), 'total': len(plan['cases'])}
                if session:
                    status['server_log'] = str(session['folder'] / 'server.log')
                write_json(args.output / 'status.json', status)
                yield run_case(args, case, banks, arena, case_identity, session)


def cohort_comparisons(plan, records):
    by_id = {record['score']['case']['id']: record['score'] for record in records}
    result = []
    for point in plan['points']:
        if 'aggregate_serial' not in point:
            continue
        measured = [point['parallel']] if point['parallel'] else point['serial']
        needed = point['serial'] + point['aggregate_serial'] + measured
        if not all(key in by_id for key in needed):
            continue

        def mean(ids):
            return sum(by_id[key]['decode_tps'] for key in ids) / len(ids)

        def acceptance(ids):
            generated = sum(by_id[key].get('draft_generated', 0) for key in ids)
            return sum(by_id[key].get('draft_accepted', 0) for key in ids) / generated if generated else None
        parallel = mean(measured)
        per_request, aggregate = mean(point['serial']), mean(point['aggregate_serial'])
        result.append({'id': point['id'], 'mode': point['mode'], 'slots': point['slots'],
                       'history_tokens_each': point['history_tokens'],
                       'aggregate_context_tokens': point['slots'] * point['history_tokens'],
                       'aggregate_decode_tps': parallel, 'serial_per_request_tps': per_request,
                       'serial_aggregate_tps': aggregate,
                       'draft_acceptance': acceptance(measured),
                       'serial_per_request_draft_acceptance': acceptance(point['serial']),
                       'serial_aggregate_draft_acceptance': acceptance(point['aggregate_serial']),
                       'gain_at_per_request_history': parallel / per_request - 1,
                       'gain_at_aggregate_history': parallel / aggregate - 1,
                       'serial_per_request_cases': point['serial'], 'serial_aggregate_cases': point['aggregate_serial'],
                       'serial_reference': ('shared A/B mean' if point['mode'] == 'target'
                                            and plan.get('target_serial_reference') == 'ab' else 'matching cohort mean'),
                       'measured_cases': measured})
    return result


def plot_results(args, plan, records, arenas):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    if args.cohort_references:
        comparisons = cohort_comparisons(plan, records)
        write_json(args.output / 'cohort-comparisons.json', comparisons)
        if comparisons:
            with (args.output / 'cohort-comparisons.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(comparisons)
    by_id = {record['score']['case']['id']: record for record in records}
    points: list[dict[str, Any]] = []
    for point in plan['points']:
        ids = point['serial'] if point['slots'] == 1 else [point['parallel']]
        if not all(key in by_id for key in ids):
            continue
        selected = [by_id[key]['score'] for key in ids]
        total = sum(row['draft_generated'] for row in selected)
        points.append({'mode': point['mode'], 'slots': point['slots'],
                       'aggregate_context_tokens': point['slots'] * point['history_tokens'],
                       'aggregate_decode_tps': sum(row['decode_tps'] for row in selected) / len(selected),
                       'draft_acceptance': sum(row['draft_accepted'] for row in selected) / total if total else None,
                       'history_tokens_each': point['history_tokens'], 'case_ids': ids})
    write_json(args.output / 'plot-data.json', points)
    if not points:
        return
    with (args.output / 'plot-data.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(points)
    styles = {1: ('#0072B2', 'o'), 2: ('#009E73', 's'), 3: ('#E69F00', '^'), 4: ('#9A58A0', 'D')}
    names = {'target': 'Target only', 'mtp': f'MTP{args.mtp_length}', 'dflash': f'DFlash{args.dflash_length}',
             'dflash-k4v': f'DFlash{args.dflash_length} + K4V'}
    for mode in args.modes:
        measured = [point for point in points if point['mode'] == mode]
        if not measured:
            continue
        complete = len(measured) == sum(point['mode'] == mode for point in plan['points'])
        fig, ax = plt.subplots(figsize=(12, 7.6))
        fig.subplots_adjust(left=.09, right=.975, top=.77, bottom=.24)
        title = (args.label or args.model.stem) + ' | ' + names[mode]
        fig.suptitle(title, x=.09, y=.97, ha='left', fontsize=min(21, max(12, 21 * 55 / len(title))),
                     fontweight='bold', color='#142230')
        fig.text(.09, .89, 'Aggregate decode throughput vs aggregate context' + ('' if complete else ' | In progress'), fontsize=14)
        for slots in sorted(args.slots):
            series = sorted((point for point in measured if point['slots'] == slots), key=lambda row: row['aggregate_context_tokens'])
            if not series:
                continue
            color, marker = styles[slots]
            cohort = 'A/B mean' if slots == 1 else '+'.join('ABCD'[:slots])
            ax.plot([point['aggregate_context_tokens'] / 1024 for point in series],
                    [point['aggregate_decode_tps'] for point in series], color=color, marker=marker, linewidth=2.4,
                    label=f'{slots} slot' + ('s' if slots > 1 else '') + f' ({cohort})')
        ax.set_xlim(0, args.context_size / 1024 * 1.015)
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Aggregate context (K tokens; 1K = 1,024 tokens)', labelpad=13)
        ax.set_ylabel('Aggregate decode speed (tokens/s)', labelpad=12)
        ax.xaxis.set_minor_locator(MultipleLocator(args.context_step / 1024))
        ax.grid(alpha=.2)
        ax.legend(loc='lower left', bbox_to_anchor=(0, 1.015), ncol=2, frameon=False)
        note = 'No speculative rollback' if mode == 'target' else 'Rollback: ' + args.recurrent_rollback
        capacity_note = '' if getattr(args, 'configured_slots', None) is None else f' | server capacity: {args.configured_slots} slots'
        footer = [f"{getattr(args, '_gpu_caption', 'CUDA GPU')} | {args.cache_type_k}/{args.cache_type_v} KV | {note} | text only" + capacity_note,
                  f'{args.decode_tokens} outputs/request; common window after all reach {args.window_start} until any reaches {args.window_end}.',
                  'Arena MiB: ' + ', '.join(f'{n} slots={arenas[mode][str(n)]}' for n in sorted(args.slots) if str(n) in arenas[mode]),
                  'X = actual combined input history. Endpoint histories shortened for output headroom.']
        if args.reuse_prefill:
            footer[-1] = 'Growing SWE prefixes; cached prefill. X = actual combined input history, excluding output headroom.'
        for index, text in enumerate(footer):
            fig.text(.09, .145 - index * .03, text, fontsize=9, color='#526171')
        for extension in ('png', 'svg'):
            fig.savefig(args.output / f'{mode}-slots.{extension}', dpi=200)
        plt.close(fig)
        if args.cohort_references:
            matched = [point for point in comparisons if point['mode'] == mode]
            if not matched:
                continue
            shared_target = mode == 'target' and plan.get('target_serial_reference') == 'ab'
            for view, context_key, serial_key in (
                    ('aggregate', 'aggregate_context_tokens', 'serial_aggregate'),
                    ('per-request', 'history_tokens_each', 'serial_per_request')):
                fig, (speed, acceptance) = plt.subplots(2, 1, figsize=(12, 9.5), sharex=True,
                                                        gridspec_kw={'height_ratios': [3, 1]})
                fig.subplots_adjust(left=.09, right=.975, top=.79, bottom=.20, hspace=.12)
                fig.suptitle(title, x=.09, y=.97, ha='left', fontsize=min(19, max(11, 19 * 60 / len(title))),
                             fontweight='bold', color='#142230')
                progress = '' if len(matched) == sum(point['mode'] == mode for point in plan['points']) else ' | In progress'
                fig.text(.09, .915, f'Matching {view} context | throughput and draft acceptance' + progress, fontsize=13)
                for slots in sorted(args.slots):
                    series = sorted((point for point in matched if point['slots'] == slots), key=lambda row: row[context_key])
                    if not series:
                        continue
                    color, marker = styles[slots]
                    cohort = '+'.join('ABCD'[:max(2, slots)])
                    x = [point[context_key] / 1024 for point in series]
                    label = '1 slot (A/B mean)' if slots == 1 else f'{slots} slots ({cohort})'
                    speed.plot(x, [point['aggregate_decode_tps'] for point in series], color=color, marker=marker,
                               linewidth=2.2, label=label)
                    if mode != 'target':
                        acceptance.plot(x, [point['draft_acceptance'] for point in series], color=color,
                                        marker=marker, linewidth=1.8)
                    if slots > 1:
                        light = tuple(.55 + .45 * channel for channel in matplotlib.colors.to_rgb(color))
                        serial_label = 'Serial A+B mean (shared reference)' if shared_target else f'Serial {cohort} mean'
                        speed.plot(x, [point[serial_key + '_tps'] for point in series], color=light,
                                   linestyle='--', linewidth=2, label=serial_label)
                        if mode != 'target':
                            acceptance.plot(x, [point[serial_key + '_draft_acceptance'] for point in series],
                                            color=light, linestyle='--', linewidth=1.8)
                speed.set_ylabel('Decode speed (tokens/s)')
                speed.set_ylim(bottom=0)
                speed.legend(loc='lower left', bbox_to_anchor=(0, 1.015), ncol=3, frameon=False, fontsize=9)
                acceptance.set_ylabel('Draft acceptance')
                acceptance.set_ylim(0, 1)
                acceptance.yaxis.set_major_formatter(PercentFormatter(1))
                acceptance.set_xlabel(('Aggregate' if view == 'aggregate' else 'Per-request') + ' context (K tokens; 1K = 1,024 tokens)')
                acceptance.xaxis.set_minor_locator(MultipleLocator(args.context_step / 1024))
                limit = args.context_size if view == 'aggregate' else max(point[context_key] for point in matched)
                acceptance.set_xlim(0, limit / 1024 * 1.015)
                if mode == 'target':
                    acceptance.text(.5, .5, 'Target only: no draft proposals', transform=acceptance.transAxes,
                                    ha='center', va='center', color='#526171')
                for axis in (speed, acceptance):
                    axis.grid(alpha=.2)
                for index, text in enumerate([
                        f"{getattr(args, '_gpu_caption', 'CUDA GPU')} | {args.cache_type_k}/{args.cache_type_v} KV | arena MiB: "
                        + ', '.join(f'{n} slots={arena}' for n, arena in sorted(arenas[mode].items())) + capacity_note,
                        f'Greedy decode | {args.decode_tokens} outputs/request | throughput window {args.window_start}-{args.window_end}',
                        ('Solid: selected-slot throughput. Dashed: measured A/B serial mean shared across target-only cohorts.'
                         if shared_target else 'Solid: selected-slot throughput. Dashed: the same cohort run serially at the matching history.'),
                        'Acceptance = whole-response accepted/proposed drafts; no proposals are shown as missing data.',
                        'Only complete measured comparisons are shown. Actual histories include the native generation boundary.']):
                    fig.text(.09, .145 - index * .025, text, fontsize=9, color='#526171')
                for extension in ('png', 'svg'):
                    fig.savefig(args.output / f'{mode}-cohort-{view}-context.{extension}', dpi=200)
                plt.close(fig)
    return points


def main(argv=None):
    args = arguments(argv)
    if args.follow_logs:
        follow_logs(args.output.resolve(), args.log_lines)
        return 0
    plan = make_plan(args)
    if args.plan_only:
        log(json.dumps(plan, indent=2))
        return 0
    for name in ('server', 'model', 'model_draft', 'mtp_model_draft', 'arena_fits_from'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve(strict=True))
    args.output = args.output.resolve()
    args.dataset_cache = args.dataset_cache.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in list(os.environ):
        if name.startswith('LLAMA_ARG_') or name in set(finder().REMOVED_ENV) | {
                'GGML_CUDA_NO_PDL', 'GGML_CUDA_KV_PAGE_TRACE', 'GGML_CUDA_TRACE_SCRATCH',
                'LLAMA_SERVER_DEBUG_FAKE_TIMING', 'OCEANUS_PROFILE', 'OCEANUS_NVTX'}:
            os.environ.pop(name, None)
    os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if args.cpu_affinity:
        cpus = set(map(int, args.cpu_affinity.split(',')))
        if not cpus <= os.sched_getaffinity(0):
            raise ValueError('requested CPU affinity includes unavailable CPUs')
        os.sched_setaffinity(0, cpus)
    filelock = importlib.import_module('filelock')
    with filelock.FileLock(str(args.output / 'controller.lock'), timeout=0):
        paths = {'target': args.model}
        if any(mode.startswith('dflash') for mode in args.modes):
            paths['dflash'] = args.model_draft
        if 'mtp' in args.modes and args.mtp_model_draft:
            paths['mtp'] = args.mtp_model_draft
        identity = {'arguments': identity_arguments(args),
                    'runtime': runtime_identity(args.server), 'models': {name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                                                                         for name, path in paths.items()}, 'dataset': DATASET, 'revision': DATASET_REVISION,
                    'hardware': hardware_identity(), 'protocol': measurement_protocol(args),
                    'backend_environment': {key: value for key, value in os.environ.items() if key.startswith(('GGML_', 'CUDA_'))},
                    'measurement_sha256': digest(ROOT / 'recurrent_measurement.py')}
        previous = args.output / 'identity.json'
        if previous.exists() and json.loads(previous.read_text(encoding='utf-8')) != identity:
            raise ValueError('output directory belongs to a different configuration or runtime; choose another --output')
        write_json(previous, identity)
        args._run_identity = identity
        write_json(args.output / 'implementation.json', {'script_sha256': digest(Path(__file__)),
                                                         'arena_finder_sha256': digest(ROOT / 'find-max-arena.py')})
        devices = identity['hardware']['nvidia_devices']
        args._gpu_caption = devices[0].split(',')[0] if len(devices) == 1 else 'CUDA_VISIBLE_DEVICES=' + str(args.gpu)
        write_json(args.output / 'plan.json', plan)
        banks, inputs = prepare_inputs(args, identity)
        if args.cohort_references:
            plan = make_plan(args, banks)
            write_json(args.output / 'plan.json', plan)
        validate_banks(plan, banks)
        args._fit_banks, args._fit_inputs = banks, inputs
        if args.prepare_only:
            write_json(args.output / 'status.json', {'stage': 'prepared', 'native_tokens': {key: len(value) for key, value in banks.items()}})
            log('Inputs prepared and verified; no arena fits or measured inference requests were run.')
            return 0
        if os.name == 'nt' and args.arena_mib is None:
            log('Windows: configure this server executable to Prefer No Sysmem Fallback before arena fitting.')
        log('The caller must provide an idle GPU. This script does not stop production services.')
        planned_slots = sorted({case['slots'] for case in plan['cases']})
        arenas = ({mode: {} for mode in args.modes} if args.reuse_prefill else
                  {mode: {str(n): fit_arena(args, mode, n) for n in planned_slots} for mode in args.modes})
        write_json(args.output / 'arenas.json', arenas)
        records = []
        reported_comparisons = set()
        if (args.output / 'failure.json').exists():
            saved = args.output / ('failure-' + str(time.time_ns()) + '.json')
            (args.output / 'failure.json').replace(saved)
        try:
            for record in measure_records(args, plan, banks, inputs, identity, arenas):
                records.append(record)
                plot_results(args, plan, records, arenas)
                if args.cohort_references:
                    for comparison in cohort_comparisons(plan, records):
                        if comparison['id'] not in reported_comparisons:
                            reported_comparisons.add(comparison['id'])
                            log('Cohort comparison: ' + json.dumps(comparison))
                score = record['score']
                log(f"Complete {score['case']['id']}: {score['decode_tps']:.3f} aggregate tokens/s ({len(records)}/{len(plan['cases'])})")
            write_json(args.output / 'status.json', {'stage': 'complete', 'executions': len(records),
                                                     'chart_points': len(plan['points']), 'requests': sum(case['slots'] for case in plan['cases'])})
        except BaseException as error:
            write_json(args.output / 'failure.json', {'error': repr(error), 'completed': len(records),
                                                      'resume': 'Fix the cause and repeat the same command. Completed samples are reused only with identical hashes.'})
            raise
    return 0


def follow_logs(directory, lines):
    current, stream = None, None
    first = True
    try:
        while True:
            if stream is not None:
                sys.stdout.buffer.write(stream.read())
                sys.stdout.buffer.flush()
            candidates = list(directory.glob('cases/*/attempt-*/server.log'))
            candidates += list(directory.glob('sessions/*/attempt-*/server.log'))
            candidates += list(directory.glob('fits/*/arena-*.log'))
            candidates += list(directory.glob('fits/*/prefix-probes/*/sessions/*/attempt-*/server.log'))
            candidates += list(directory.glob('inputs/renderer/server.log'))
            active = directory / 'active-server.json'
            try:
                current_server = json.loads(active.read_text(encoding='utf-8'))
            except (FileNotFoundError, json.JSONDecodeError):
                current_server = None
            live = Path(current_server['log']) if current_server else None
            latest = live if live and live.exists() else max(candidates, key=lambda path: path.stat().st_mtime_ns, default=None)
            if latest is not None and latest != current:
                if stream is not None:
                    sys.stdout.buffer.write(stream.read())
                    stream.close()
                current = latest
                stream = current.open('rb')
                sys.stdout.buffer.write(('\n=== ' + str(current.relative_to(directory)) + ' ===\n').encode())
                if first:
                    initial = stream.read()
                    if lines:
                        sys.stdout.buffer.write(b''.join(initial.splitlines(keepends=True)[-lines:]))
                    first = False
                sys.stdout.buffer.flush()
            time.sleep(.4)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        if stream is not None:
            stream.close()


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())
