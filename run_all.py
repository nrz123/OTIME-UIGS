"""Run the archived OTIME-UIGS experiment protocols in dependency order.
Place this file beside compare.py in a fresh GitHub release working copy.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parent


def plan(jobs, raw, skip_prepare=False, no_figures=False):
    j = ['--jobs', str(jobs)]
    geometry = ['--methods', 'UIGS', 'Frozen-UIGS', 'Sliding-PCA', 'Incremental-PCA']
    tasks = []
    def add(*args):
        tasks.append(['compare.py', *args])
    if not skip_prepare:
        tasks.append(['prepare_reproduction.py', '--raw', str(raw)])
    tasks.append(['-m', 'pytest', '-q'])
    add('pilot', *j)
    add('main', *j)
    add('analyze-main')
    add('future')
    add('extended', *j)
    add('calendar')
    add('geometry', *j)
    add('analyze-extended')
    add('final-run', '--datasets', 'ML1MTail', *geometry, '--seeds', '7', *j)
    add('final-baselines')
    add('final-summary')
    add('cross-run', '--datasets', 'ML100KTail', 'AmazonBeautyTail', *geometry, '--seeds', '7', *j)
    for study in ('cross-classic', 'cross-recent', 'cross-tdtl', 'cross-replay-budget', 'cross-replay-summary'):
        add(study)
    add('cross-targeted', *j)
    add('cross-targeted-summary')
    add('cross-summary')
    add('final-geometry-summary')
    add('drift', *j)
    add('drift-control')
    add('drift-summary')
    add('controlled-drift', *j)
    add('controlled-drift', '--scenarios', 'RealKnown', '--seeds', '7', *j)
    add('controlled-drift', '--scenarios', 'LocalDrift', '--seeds', '7', *j)
    for interval in ('16', '512'):
        add('controlled-drift', '--scenarios', 'Abrupt', 'RealKnown', '--seeds', '7', '--methods', 'Sliding-PCA', '--interval', interval, *j)
    for study in ('controlled-baselines', 'controlled-oracle', 'controlled-budget', 'controlled-check', 'controlled-summary', 'controlled-real-stats'):
        add(study)
    add('final-run', '--datasets', 'RealKnown', '--methods', 'UIGS', 'Frozen-UIGS', '--seeds', '13', '23', *j)
    add('final-known-summary')
    add('final-return')
    add('warmup', *j)
    add('raw-study', 'rating', *j)
    add('raw-study', 'scale', *j)
    add('raw-lifecycle')
    add('raw-summary')
    add('submission', *j)
    add('submission-baselines')
    add('submission-later', *j)
    add('submission-scale')
    add('submission-summary')
    add('submission-check')
    for dataset in ('ML100K', 'ML1M', 'AmazonBeauty'):
        add('scale', '--name', dataset, '--raw', '@LEGACY_RAW@', '--sizes', '1000', '10000', '50000', '--queries', '10')
    tasks.append(['paper_compare.py', '--results-root', '.', '--out', '@COMPARISON@'])
    if not no_figures:
        tasks.append(['plot_results.py', '--tables', 'cross_study', '--out', '@FIGURES@'])
    return tasks


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def legacy_aliases(raw, dest):
    manifest = json.loads((ROOT / 'protocol/data_manifest.json').read_text(encoding='utf-8'))
    aliases = {'ML100K': 'ml-100k(1).zip', 'ML1M': 'ml-1m.zip', 'AmazonBeauty': 'All_Beauty.jsonl.gz'}
    for name, spec in manifest['sources'].items():
        candidates = [raw / spec['filename'], raw / spec['archive_filename'], raw / aliases[name]]
        source = next((p for p in candidates if p.is_file() and digest(p) == spec['sha256']), None)
        if source is None:
            raise ValueError(f'No exact archived source for {name} in {raw}')
        target = dest / aliases[name]
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)


def verify_inputs(root=ROOT):
    manifest = json.loads((ROOT / 'protocol/data_manifest.json').read_text(encoding='utf-8'))
    for rel, info in manifest['inputs'].items():
        path = root / rel
        if not path.is_file() or digest(path) != info['sha256']:
            raise ValueError(f'Missing or changed archived input: {rel}. Prepare in a fresh copy first.')


def verify_cross(root=ROOT):
    path = root / 'cross_study/progress.csv'
    with path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 30 or any(r['full'].lower() != 'true' or r['completed'] != r['expected'] for r in rows):
        raise RuntimeError(f'Incomplete cross-dataset results: {path}')


def make_workspace(dest, skip_prepare):
    """Copy code and protocol only. Never reuse old prediction or result files."""
    hashes = json.loads((ROOT / 'protocol/original_code_sha256.json').read_text(encoding='utf-8'))
    for rel in [*hashes, 'prepare_reproduction.py', 'paper_compare.py', 'plot_results.py', 'smoke_test.py', 'test_paper_compare.py']:
        src = ROOT / rel
        if rel in hashes and digest(src) != hashes[rel]:
            raise ValueError(f'Original code changed: {rel}; use the exact release for paper reproduction')
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    for folder in ('protocol', 'paper_results'):
        shutil.copytree(ROOT / folder, dest / folder)
    if skip_prepare:
        verify_inputs(ROOT)
        manifest = json.loads((ROOT / 'protocol/data_manifest.json').read_text(encoding='utf-8'))
        for rel in manifest['inputs']:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
        for folder in ('metadata', 'validation'):
            base = ROOT / 'protocol' / folder
            for src in base.rglob('*'):
                if src.is_file():
                    target = dest / src.relative_to(base)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, target)
        verify_inputs(dest)


def combine_scale(work):
    rows = []
    for name in ('ML100K','ML1M','AmazonBeauty'):
        with (work / 'results' / f'scale_{name}.csv').open(newline='',encoding='utf-8') as f:
            table = list(csv.reader(f))
        if len(table) != 31 or (rows and table[0] != rows[0]):
            raise ValueError(f'Incomplete legacy scale test: {name}')
        rows.extend(table if not rows else table[1:])
    with (work/'results/scale_all.csv').open('w',newline='',encoding='utf-8') as f:
        csv.writer(f).writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, default=ROOT / 'raw_datasets')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--skip-prepare', action='store_true', help='Reuse and verify already prepared input CSVs; raw archives are still needed for legacy scale tests.')
    p.add_argument('--no-figures', action='store_true')
    p.add_argument('--out', type=Path, help='New directory for this run (default: local_test/all_<timestamp>). Use a short local path on Windows if needed.')
    p.add_argument('--dry-run', action='store_true', help='Print all commands without executing them.')
    a = p.parse_args()
    if a.jobs < 1:
        p.error('--jobs must be >= 1')
    raw = a.raw.resolve()
    tasks = plan(a.jobs, raw, a.skip_prepare, a.no_figures)
    for n, task in enumerate(tasks, 1):
        print(f'[{n:02d}/{len(tasks)}] python ' + subprocess.list2cmdline(task), flush=True)
    if a.dry_run:
        return
    if not (ROOT / 'compare.py').is_file() or not (ROOT / 'protocol/data_manifest.json').is_file():
        p.error('Place run_all.py in the GitHub release root beside compare.py.')
    logdir = a.out.resolve() if a.out else ROOT / 'local_test' / ('all_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    logdir.mkdir(parents=True)
    print(f'Logs: {logdir}', flush=True)
    work = logdir / 'work'
    make_workspace(work, a.skip_prepare)
    print(f'Isolated experiment workspace: {work}', flush=True)
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUNBUFFERED'] = '1'
    with tempfile.TemporaryDirectory(prefix='raw_aliases_', dir=logdir) as tmp:
        legacy_aliases(raw, Path(tmp))
        for n, task in enumerate(tasks, 1):
            replacements = {'@LEGACY_RAW@': tmp, '@FIGURES@': str(logdir/'figures'), '@COMPARISON@': str(logdir/'paper_comparison')}
            task = [replacements.get(arg,arg) for arg in task]
            if task[0] == 'paper_compare.py':
                combine_scale(work)
            name = task[1] if task[0] == 'compare.py' else Path(task[0]).stem
            name = name.replace('-', '_') if name != '-m' else 'pytest'
            logfile = logdir / f'{n:02d}_{name}.log'
            command = [sys.executable, *task]
            print(f'\n[{n:02d}/{len(tasks)}] {subprocess.list2cmdline(command)}', flush=True)
            with logfile.open('w', encoding='utf-8') as log:
                log.write(subprocess.list2cmdline(command) + '\n')
                log.flush()
                with subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as proc:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end='', flush=True)
                    code = proc.wait()
                if code:
                    raise SystemExit(f'Failed at step {n}: {name} (exit {code}). See {logfile}')
            if task[0] == 'prepare_reproduction.py':
                verify_inputs(work)
            if task[:2] == ['compare.py', 'cross-summary']:
                verify_cross(work)
    print(f'All {len(tasks)} scheduled steps completed. Logs: {logdir}', flush=True)
    print(f'Manuscript comparison: {logdir / "paper_comparison"}', flush=True)


if __name__ == '__main__':
    main()
