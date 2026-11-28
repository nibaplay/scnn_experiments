"""Run all 50 Figure 1 CPU configs with resumable, measured worker processes.

Only result pickles created by this checkout are read. No GPU jobs are launched.
Limits are local run policies, not claimed minimum hardware requirements.
"""
import argparse
import ctypes
from datetime import datetime
import hashlib
from ctypes import wintypes
import json
import logging
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GROUP = 'figure_1_cpu_full'
ART = ROOT / 'reproduction/artifacts'


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


class Counters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]


def memory_info(pid):
    if os.name != 'nt':
        return {}
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    handle = kernel.OpenProcess(0x1000 | 0x0010, False, pid)
    if not handle:
        return {}
    try:
        stats = Counters()
        stats.cb = ctypes.sizeof(stats)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(stats), stats.cb):
            return {'rss_bytes': stats.WorkingSetSize, 'peak_rss_bytes': stats.PeakWorkingSetSize, 'peak_commit_bytes': stats.PeakPagefileUsage}
        return {}
    finally:
        kernel.CloseHandle(handle)


def process_tree_memory(pid):
    if os.name != 'nt':
        return memory_info(pid)
    class Entry(ctypes.Structure):
        _fields_ = [('dwSize',wintypes.DWORD),('cntUsage',wintypes.DWORD),('th32ProcessID',wintypes.DWORD),('th32DefaultHeapID',ctypes.c_size_t),('th32ModuleID',wintypes.DWORD),('cntThreads',wintypes.DWORD),('th32ParentProcessID',wintypes.DWORD),('pcPriClassBase',wintypes.LONG),('dwFlags',wintypes.DWORD),('szExeFile',wintypes.WCHAR*260)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype=wintypes.HANDLE
    kernel.Process32FirstW.argtypes=[wintypes.HANDLE,ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes=[wintypes.HANDLE,ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    snapshot=kernel.CreateToolhelp32Snapshot(2,0)
    pairs=[]
    try:
        entry=Entry();entry.dwSize=ctypes.sizeof(entry)
        more=kernel.Process32FirstW(snapshot,ctypes.byref(entry))
        while more:
            pairs.append((entry.th32ProcessID,entry.th32ParentProcessID))
            more=kernel.Process32NextW(snapshot,ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    members={pid}
    for _ in range(8):
        found={child for child,parent in pairs if parent in members}
        if found <= members:break
        members |= found
    return {'peak_rss_bytes':sum(memory_info(member).get('peak_rss_bytes',0) for member in members)}


def terminate_tree(proc):
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    elif proc.poll() is None:
        proc.terminate()


def load_configs():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from exp_configs.figure_1_cpu_full import EXPERIMENTS
    from experiment_utils.configs import expand_config_list
    return expand_config_list(EXPERIMENTS[GROUP])


def result_files_complete(directory, config):
    """Respect the upstream serializer: Torch saves a state dict as model.pt."""
    model_name = 'model.pt' if config['model']['name'] == 'torch_mlp' else 'model.pkl'
    return all((directory/name).exists() for name in ('config.json','metrics.pkl','return_value.pkl',model_name))


def worker(index, force=False):
    os.chdir(ROOT)
    configs = load_configs()
    from experiment_utils.configs import hash_dict
    from experiment_utils.experiments import run_or_load
    from scaffold.runners import run_experiment, run_active_set_experiment
    config = configs[index]
    run_id = hash_dict(config)
    logger = logging.getLogger('stage2')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    result_dir = ROOT / 'results' / GROUP / run_id
    cached = result_files_complete(result_dir, config) and not force
    started_at = datetime.now().astimezone().isoformat(timespec='seconds')
    start = time.perf_counter()
    run_or_load(logger, config, run_active_set_experiment if config.get('active_set') else run_experiment,
                str(ROOT / 'data'), str(ROOT / 'results' / GROUP), not cached)
    elapsed = time.perf_counter() - start
    status = pickle.loads((ROOT / 'results' / GROUP / run_id / 'return_value.pkl').read_bytes())
    data = {'index': index, 'run_id': run_id, 'cached': cached, 'runner_and_serialization_seconds': elapsed,
            'success': bool(status.get('success')), 'memory': memory_info(os.getpid()),
            'worker_started_at': started_at, 'worker_finished_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'metrics_sha256': hashlib.sha256((result_dir/'metrics.pkl').read_bytes()).hexdigest()}
    write_json(ART / 'stage2_workers' / f'{index:03d}.json', data)
    print(json.dumps(data), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--manifest-name', default='stage2_execution.json')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--timeout-minutes', type=float, default=20)
    parser.add_argument('--memory-limit-gib', type=float, default=3.5)
    parser.add_argument('--indices', nargs='*', type=int)
    args = parser.parse_args()
    if Path(args.manifest_name).name != args.manifest_name:parser.error('manifest-name must be a plain file name')
    if not 1 <= args.threads <= 16:parser.error('threads must be 1..16')
    if args.timeout_minutes <= 0 or args.memory_limit_gib <= 0:parser.error('budgets must be positive')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    os.environ['PYTHONUTF8'] = '1'
    ART.mkdir(exist_ok=True)
    (ART / 'stage2_workers').mkdir(exist_ok=True)
    if args.worker is not None:
        return worker(args.worker,args.force)
    configs = load_configs()
    from experiment_utils.configs import hash_dict
    order = sorted(range(len(configs)), key=lambda i: (2 if configs[i].get('active_set') else 0 if configs[i]['model']['name']=='torch_mlp' else 1, configs[i]['model'].get('sign_patterns',{}).get('n_samples',0), i))
    if args.indices is not None and any(i < 0 or i >= len(configs) for i in args.indices):
        parser.error('indices must be in 0..49')
    if args.indices is not None:
        order = [i for i in order if i in args.indices]
    manifest_path = ART / args.manifest_name
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {'group': GROUP, 'expected_configs': len(configs), 'runs': {}}
    manifest.update({'threads': args.threads, 'timeout_minutes': args.timeout_minutes, 'memory_limit_gib': args.memory_limit_gib, 'date': datetime.now().astimezone().date().isoformat()})
    logs = ROOT / 'reproduction/logs' / ('stage2' if args.manifest_name == 'stage2_execution.json' else Path(args.manifest_name).stem)
    logs.mkdir(parents=True, exist_ok=True)
    for index in order:
        old = manifest['runs'].get(str(index), {})
        result_dir = ROOT/'results'/GROUP/hash_dict(configs[index])
        complete_files = result_files_complete(result_dir, configs[index])
        if not args.force and old.get('state') == 'completed' and complete_files:
            saved = json.loads((result_dir/'config.json').read_text(encoding='utf-8'))
            if saved != json.loads(json.dumps(configs[index])):
                raise ValueError(f'Cached configuration mismatch: {index}')
            if old.get('metrics_sha256') and hashlib.sha256((result_dir/'metrics.pkl').read_bytes()).hexdigest() != old['metrics_sha256']:
                raise ValueError(f'Cached metrics fingerprint mismatch: {index}')
            continue
        conf = configs[index]
        label = 'active' if conf.get('active_set') else conf['model']['name']
        print(f'RUN {index+1}/{len(configs)} {label} patterns={conf["model"].get("sign_patterns",{}).get("n_samples")} seed={conf["seed"]}', flush=True)
        start = time.perf_counter()
        maximum = 0
        state = 'completed'
        extra_args = ['--force'] if args.force else []
        with (logs / f'{index:03d}.log').open('w', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--worker',str(index),'--threads',str(args.threads)]+extra_args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                maximum = max(maximum, process_tree_memory(proc.pid).get('peak_rss_bytes', 0))
                if time.perf_counter()-start > args.timeout_minutes*60:
                    state = 'time_budget_exceeded'
                    terminate_tree(proc)
                    break
                if maximum > args.memory_limit_gib*1024**3:
                    state = 'memory_budget_exceeded'
                    terminate_tree(proc)
                    break
                time.sleep(.5)
            proc.wait()
        if state == 'completed' and proc.returncode != 0:
            state = 'failed'
        record = {'state': state, 'exit_code': proc.returncode, 'process_wall_seconds': time.perf_counter()-start,
                  'sampled_process_peak_rss_bytes': maximum, 'monitor_version': 'windows_process_tree_v2', 'run_id': hash_dict(conf)}
        detail = ART / 'stage2_workers' / f'{index:03d}.json'
        if state == 'completed' and detail.exists():
            record.update(json.loads(detail.read_text(encoding='utf-8')))
        manifest['runs'][str(index)] = record
        write_json(manifest_path, manifest)
        print(f'FINISHED {index} state={state} elapsed={record["process_wall_seconds"]:.1f}s peak={maximum/1024**2:.0f}MiB', flush=True)
        if state != 'completed':
            print('Stopped after unmet run condition; see execution manifest and per-run log.', flush=True)
            return 2
    print(f'DONE: {len(manifest["runs"])} recorded workers.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
