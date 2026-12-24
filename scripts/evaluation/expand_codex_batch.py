"""Expand a completed engineering subset without rerunning its successful tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-unchanged-only', action='store_true',
                        help='For a revised benchmark, reuse only completed tasks with identical prompt/input hashes')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    old = read(args.source_run/'selection.json')
    full = read(args.selection)
    old_tasks = {r['task_id']:r for r in old['tasks']}
    tasks = {r['task_id']:r for r in full['tasks']}
    if len(tasks) != len(full['tasks']) or not old_tasks.keys() <= tasks.keys():
        raise ValueError('Target selection must be a unique superset')
    for key in ('model','reasoning_effort'):
        if old.get(key) != full.get(key):
            raise ValueError(f'Changed model protocol: {key}')
    for task_id, task in tasks.items():
        path = Path(task['question_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != task['question_sha256']:
            raise ValueError(f'Question changed: {task_id}')
        for modality, expected in task.get('input_sha256',{}).items():
            if hashlib.sha256((path.parent/f'{modality}.txt').read_bytes()).hexdigest() != expected:
                raise ValueError(f'Spectrum changed: {task_id}')
        if task_id in old_tasks:
            for key in ('question_sha256','input_sha256'):
                if task.get(key) != old_tasks[task_id].get(key):
                    if not args.reuse_unchanged_only:
                        raise ValueError(f'Source and destination task differ: {task_id}')
    old_status = read(args.source_run/'status.json')
    preserved = {k:v for k,v in old_status.items() if v['status']=='completed'}
    if not preserved.keys() <= tasks.keys():
        raise ValueError('Completed task is outside the target cohort')
    if args.reuse_unchanged_only:
        preserved = {k:v for k,v in preserved.items() if all(
            old_tasks[k].get(field) == tasks[k].get(field)
            for field in ('question_sha256','input_sha256'))}
    frozen = {**old, 'tasks':full['tasks']}
    for key in ('benchmark','unique_molecules','unique_connectivities','records','sampling',
                'metadata_annotation'):
        if key in full:
            frozen[key] = full[key]
    frozen['expanded_from'] = str(args.source_run.resolve())
    frozen['reuse_unchanged_only'] = args.reuse_unchanged_only
    statuses = {key:({**preserved[key], 'reused_from': str(args.source_run.resolve())}
                    if key in preserved else {'status':'pending'}) for key in tasks}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}-',dir=output.parent))
    # Keep the source intact; an interrupted copy remains explicitly separate.
    for key in preserved:
        if not (args.source_run/key/'response.txt').is_file():
            raise FileNotFoundError(f'Completed task has no final response: {key}')
        shutil.copytree(args.source_run/key, staging/key)
        log = args.source_run/f'{key}.launcher.log'
        if log.exists():
            shutil.copy2(log, staging/log.name)
    (staging/'selection.json').write_text(json.dumps(frozen,indent=2)+'\n')
    (staging/'status.json').write_text(json.dumps(statuses,indent=2)+'\n')
    if output.exists():
        raise FileExistsError(output)
    staging.rename(output)
    print(json.dumps({'output':str(output), 'tasks':len(tasks),
                      'completed_preserved':len(preserved), 'remaining':len(tasks)-len(preserved),
                      'paid_calls':0}))


if __name__ == '__main__':
    main()
