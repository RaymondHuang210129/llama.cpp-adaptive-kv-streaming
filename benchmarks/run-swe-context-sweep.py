#!/usr/bin/env python3
"""Reproduce Oceanus SWE slot/context curves with a caller-selected model and GPU."""
import argparse
from contextlib import contextmanager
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
    parser.add_argument('--context-size', type=int, default=262144, help='combined active context budget, in tokens')
    parser.add_argument('--context-step', type=int, default=8192, help='history increment per slot, not aggregate increment')
    parser.add_argument('--max-history', type=int, help='maximum nominal per-slot history; default: context-size')
    parser.add_argument('--decode-tokens', type=int, default=512)
    parser.add_argument('--window-start', type=int, default=32)
    parser.add_argument('--window-end', type=int, help='default: decode-tokens minus 32')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--ubatch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--cpu-affinity', help='optional Linux CPU list, for example 0,2,4,6')
    parser.add_argument('--gpu', help='CUDA_VISIBLE_DEVICES selector; omit to retain the caller selection')
    parser.add_argument('--arena-mib', type=int, help='fixed arena override; omit to fit every mode/slot count')
    parser.add_argument('--initial-arena-mib', type=int, default=2240)
    parser.add_argument('--arena-reserve-mib', type=int, default=0, help='optional historical-comparison reserve; default: use the fitted maximum')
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
    if not 512 <= args.context_size <= 262144 or not 1 <= args.context_step <= args.max_history <= args.context_size:
        parser.error('invalid context grid; supported combined budget: 512-262144 tokens')
    if not 1 <= args.window_start < args.window_end <= args.decode_tokens or args.decode_tokens + 16 >= args.context_size:
        parser.error('invalid output length or middle-token window')
    if not 1 <= args.batch_size <= 2**31 - 1 or not 1 <= args.ubatch_size <= args.batch_size or args.threads < 1:
        parser.error('invalid batch, microbatch, or thread count')
    if args.initial_arena_mib < 1 or args.arena_reserve_mib < 0 or args.arena_mib is not None and args.arena_mib < 1:
        parser.error('invalid arena configuration')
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


def make_plan(args):
    cases, points = {}, []
    reserve = args.decode_tokens + 16
    for n in sorted(args.slots):
        grid = range(args.context_step, min(args.max_history, args.context_size // n) + 1, args.context_step)
        if not grid:
            raise ValueError(f'no context points for {n} slots; reduce --context-step or select fewer slots')
        for point in grid:
            history = min(point, args.context_size // n - reserve)
            if history < 1:
                raise ValueError('context budget leaves no history for the requested outputs')
            for mode in args.modes:
                labels = list('ABCD'[:max(2, n)])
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
    singles = {key for point in points if point['slots'] == 1 for key in point['serial']}
    endpoints = [point for point in points if point['point_tokens'] == max(
        value['point_tokens'] for value in points if value['slots'] == point['slots'])]
    order, seen = [], set()
    for point in endpoints + sorted(points, key=lambda value: (value['point_tokens'], args.modes.index(value['mode']), value['slots'])):
        for key in point['serial'] + ([point['parallel']] if point['parallel'] else []):
            if key not in seen and (cases[key]['slots'] > 1 or key in singles):
                seen.add(key)
                order.append(cases[key])
    if not order:
        raise ValueError('context grid contains no cases')
    return {'cases': order, 'points': points, 'context_size': args.context_size,
            'context_step_per_slot': args.context_step, 'outputs': args.decode_tokens, 'reserve_per_slot': reserve}


def validate_banks(plan, banks):
    for case in plan['cases']:
        for label in case['labels']:
            if len(banks.get(label, [])) < case['history_tokens']:
                raise ValueError(f"insufficient natural history for {label} in {case['id']}; reduce --max-history or context")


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


def server_command(args, mode, slots, arena, port):
    command = [str(args.server), '--model', str(args.model), '--ctx-size', str(args.context_size),
               '--batch-size', str(args.batch_size), '--ubatch-size', str(args.ubatch_size), '--parallel', str(slots),
               '--n-gpu-layers', '999', '--flash-attn', 'on', '--cache-type-k', args.cache_type_k,
               '--cache-type-v', args.cache_type_v, '--shared-device-memory-mib', str(arena), '--fit', 'off',
               '--spec-type', MODES[mode], '--host', '127.0.0.1', '--port', str(port), '--offline',
               '--no-context-shift', '--cache-ram', '0', '--no-warmup', '--no-webui', '--no-mmproj',
               '--threads', str(args.threads), '--threads-batch', str(args.threads), '-lv', '3']
    if slots > 1:
        command.append('--kv-unified')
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
        return banks, manifest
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
    return banks, manifest


def fit_arena(args, mode, slots):
    if args.arena_mib is not None:
        return args.arena_mib
    directory = args.output / 'fits' / f'{mode}-n{slots}'
    result = directory / 'result.json'
    if not result.exists():
        if directory.exists():
            saved = directory.with_name(directory.name + '-interrupted-' + str(time.time_ns()))
            directory.rename(saved)
            log('Retained incomplete resource fit: ' + str(saved))
        directory.mkdir(parents=True)
        argv = ['--server', str(args.server), '--model', str(args.model), '--parallel', str(slots),
                '--probe-selected', str(slots), '--context-size', str(args.context_size), '--probe-mode', 'preflight',
                '--decode-tokens', '16', '--batch-size', str(args.batch_size), '--ubatch-size', str(args.ubatch_size),
                '--cache-type-k', args.cache_type_k, '--cache-type-v', args.cache_type_v, '--spec-mode',
                'none' if mode == 'target' else mode, '--draft-length', str(depth(args, mode)),
                '--initial-arena-mib', str(args.initial_arena_mib), '--port', str(free_port()),
                '--no-warmup', '--no-webui', '--verbosity', '4', '--output', str(directory)]
        draft = args.mtp_model_draft if mode == 'mtp' else args.model_draft if mode.startswith('dflash') else None
        if draft:
            argv += ['--model-draft', str(draft)]
        if args.recurrent_rollback:
            argv += ['--recurrent-rollback', args.recurrent_rollback]
        if mode == 'dflash-k4v':
            argv += ['--ngram-n', str(args.ngram_n), '--ngram-m', str(args.ngram_m), '--ngram-min-hits', str(args.ngram_min_hits)]
        log(f'Fit arena: {mode}, {slots} slots')
        write_json(args.output / 'status.json', {'stage': 'fitting', 'mode': mode, 'slots': slots})
        config = finder().arguments(argv)
        finder().fit(config)
    report = json.loads(result.read_text(encoding='utf-8'))
    if (report['context_size'] != args.context_size or report['context_semantics']['slots'] != slots
            or report['spec_mode'] != ('none' if mode == 'target' else mode)
            or report['next_mib_rejected'] != report['arena_mib'] + 1 or report['startup_warmup']):
        raise ValueError('incompatible or incomplete arena-fit report: ' + str(result))
    if slots > 1 and report['max_observed_text_decode_selection'] != slots:
        raise ValueError(f'{mode}: this hardware/runtime did not qualify {slots} simultaneous slots; select fewer --slots')
    arena = report['arena_mib'] - args.arena_reserve_mib
    if arena <= 0:
        raise ValueError('arena reserve exceeds the fitted ceiling')
    return arena


def score_case(args, case, rows, text):
    n = case['slots']
    if len(rows) != n or {row['id_slot'] for row in rows} != set(range(n)):
        raise ValueError('completion streams did not use distinct requested slots')
    for row in rows:
        timing = row['timings']
        if (len(row['tokens']) != args.decode_tokens or timing['predicted_n'] != args.decode_tokens
                or timing['prompt_n'] != case['history_tokens'] or timing['cache_n'] != 0):
            raise ValueError('incomplete, cached, or context-truncated completion')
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
    if n > 1 and (not selected or set(selected) != {n}):
        raise ValueError(f"{case['id']}: decode used a smaller subset; no {n}-slot rate is published")
    if re.search(r'CUDA error|CUBLAS_STATUS_ALLOC_FAILED|failed to process speculative batch', text):
        raise ValueError('runtime error in completed server log')
    window = decode_window(rows, lower=args.window_start, upper=args.window_end)
    generated = sum(row['timings'].get('draft_n', 0) for row in rows)
    accepted = sum(row['timings'].get('draft_n_accepted', 0) for row in rows)
    return {'case': case, 'aggregate_context_tokens': n * case['history_tokens'],
            'decode_tps': window['tokens_per_second'], 'window': window,
            'draft_generated': generated, 'draft_accepted': accepted,
            'draft_acceptance': accepted / generated if generated else None}


def run_case(args, case, banks, arena, identity):
    directory = args.output / 'cases' / case['id']
    previous = completed_case(directory, identity)
    if previous:
        return previous
    receipt = directory / 'streams-receipt.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        if saved['identity'] != identity or digest(directory / 'streams.json') != saved['streams_sha256']:
            raise ValueError('retained raw sample identity or checksum differs')
        folder = Path(saved['artifact_directory'])
        rows = json.loads((directory / 'streams.json').read_text(encoding='utf-8'))
        score = score_case(args, case, rows, (folder / 'server.log').read_text(encoding='utf-8', errors='replace'))
        record = dict(saved, score=score, arena_mib=arena)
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
    port = free_port()
    command = server_command(args, case['mode'], case['slots'], arena, port)
    prompts = [banks[label][-case['history_tokens']:] for label in case['labels']]
    payload = {'prompt': prompts[0] if case['slots'] == 1 else prompts, 'n_predict': args.decode_tokens,
               'temperature': 0, 'top_k': 1, 'seed': 1234, 'ignore_eos': True, 'cache_prompt': False}
    log(f"Measure {case['id']}: {case['slots']} slots, {case['history_tokens']} history tokens each, arena {arena} MiB")
    with server_process(args, command, folder) as url:
        props = request_json(url + '/props', timeout=args.request_timeout)
        if props['total_slots'] != case['slots']:
            raise ValueError('server reports an incompatible slot capacity')
        if case['slots'] > 1 and props.get('stream_context_limits', {}).get('selected_group') != args.context_size:
            raise ValueError('server reports an incompatible combined context budget')
        write_json(folder / 'props.json', props)
        rows = stream_completions(url + '/completion', payload, case['slots'], args.request_timeout)
        # Absolute monotonic timestamps are local evidence; rate uses only differences.
        write_json(directory / 'streams.json', rows)
        write_json(directory / 'streams-receipt.json', {'identity': identity,
                                                        'streams_sha256': digest(directory / 'streams.json'), 'artifact_directory': str(folder)})
    text = (folder / 'server.log').read_text(encoding='utf-8', errors='replace')
    score = score_case(args, case, rows, text)
    record = {'identity': identity, 'score': score, 'streams_sha256': digest(directory / 'streams.json'),
              'artifact_directory': str(folder), 'arena_mib': arena}
    write_json(directory / 'complete.json', record)
    return record


def plot_results(args, plan, records, arenas):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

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
        footer = [f"{getattr(args, '_gpu_caption', 'CUDA GPU')} | {args.cache_type_k}/{args.cache_type_v} KV | {note} | text only",
                  f'{args.decode_tokens} outputs/request; common window after all reach {args.window_start} until any reaches {args.window_end}.',
                  'Arena MiB: ' + ', '.join(f'{n} slots={arenas[mode][str(n)]}' for n in sorted(args.slots)),
                  'X = actual combined input history. Endpoint histories shortened for output headroom.']
        for index, text in enumerate(footer):
            fig.text(.09, .145 - index * .03, text, fontsize=9, color='#526171')
        for extension in ('png', 'svg'):
            fig.savefig(args.output / f'{mode}-slots.{extension}', dpi=200)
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
    for name in ('server', 'model', 'model_draft', 'mtp_model_draft'):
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
        identity = {'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                                  if key not in ('prepare_only', 'plan_only', 'dataset_cache', 'startup_timeout', 'request_timeout', 'follow_logs', 'log_lines')},
                    'runtime': runtime_identity(args.server), 'models': {name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                                                                         for name, path in paths.items()}, 'dataset': DATASET, 'revision': DATASET_REVISION,
                    'hardware': hardware_identity(), 'protocol': 'oceanus-swe-slots-v1',
                    'backend_environment': {key: value for key, value in os.environ.items() if key.startswith(('GGML_', 'CUDA_'))},
                    'measurement_sha256': digest(ROOT / 'recurrent_measurement.py')}
        previous = args.output / 'identity.json'
        if previous.exists() and json.loads(previous.read_text(encoding='utf-8')) != identity:
            raise ValueError('output directory belongs to a different configuration or runtime; choose another --output')
        write_json(previous, identity)
        write_json(args.output / 'implementation.json', {'script_sha256': digest(Path(__file__)),
                                                         'arena_finder_sha256': digest(ROOT / 'find-max-arena.py')})
        devices = identity['hardware']['nvidia_devices']
        args._gpu_caption = devices[0].split(',')[0] if len(devices) == 1 else 'CUDA_VISIBLE_DEVICES=' + str(args.gpu)
        write_json(args.output / 'plan.json', plan)
        banks, inputs = prepare_inputs(args, identity)
        validate_banks(plan, banks)
        if args.prepare_only:
            write_json(args.output / 'status.json', {'stage': 'prepared', 'native_tokens': {key: len(value) for key, value in banks.items()}})
            log('Inputs prepared and verified; no arena fits or measured inference requests were run.')
            return 0
        if os.name == 'nt' and args.arena_mib is None:
            log('Windows: configure this server executable to Prefer No Sysmem Fallback before arena fitting.')
        log('The caller must provide an idle GPU. This script does not stop production services.')
        arenas = {mode: {str(n): fit_arena(args, mode, n) for n in sorted(args.slots)} for mode in args.modes}
        write_json(args.output / 'arenas.json', arenas)
        records = []
        if (args.output / 'failure.json').exists():
            saved = args.output / ('failure-' + str(time.time_ns()) + '.json')
            (args.output / 'failure.json').replace(saved)
        try:
            for case in plan['cases']:
                case_identity = {'run': identity, 'case': case, 'arena_mib': arenas[case['mode']][str(case['slots'])],
                                 'inputs': inputs['tokens']}
                write_json(args.output / 'status.json', {'stage': 'running', 'case': case,
                                                         'completed': len(records), 'total': len(plan['cases'])})
                record = run_case(args, case, banks, arenas[case['mode']][str(case['slots'])], case_identity)
                records.append(record)
                plot_results(args, plan, records, arenas)
                score = record['score']
                log(f"Complete {case['id']}: {score['decode_tps']:.3f} aggregate tokens/s ({len(records)}/{len(plan['cases'])})")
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
            candidates += list(directory.glob('fits/*/arena-*.log'))
            candidates += list(directory.glob('inputs/renderer/server.log'))
            latest = max(candidates, key=lambda path: path.stat().st_mtime_ns, default=None)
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
