"""Score one model on all tasks, with 95% bootstrap intervals: R1 / R2 accuracy per evidence step, R3 success rate.

    python src/eval/calculate_score.py --model google/gemini-4-argon

Prints the tables and writes outputs/<model>/scores.json (run extract_answer.py first for R1 / R2).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils import OUTPUTS, QA_TASKS, SIM_TASKS, read_jsonl, slug

B, SEED = 10000, 20261108


def ci(x):
    """mean (%) and its 95% percentile bootstrap interval"""
    x = np.asarray(x, dtype=float)
    boot = x[np.random.default_rng(SEED).integers(0, len(x), (B, len(x)))].mean(axis=1)
    return round(100 * float(x.mean()), 1), [round(float(v), 1) for v in np.percentile(boot, [2.5, 97.5]) * 100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--output-dir', default=OUTPUTS, type=Path)
    a = ap.parse_args()
    root = a.output_dir / slug(a.model)
    scores = {'model': a.model, 'R1-R2': {}, 'R3': {}}

    # output the score
    print(f'## {a.model}\n\n| task | step | n | judge (%) | exact (%) |\n|---|---:|---:|---|---|')
    for task in QA_TASKS:
        rows = read_jsonl(root / f'{task}.jsonl')
        if not rows or 'exact' not in rows[0]:
            continue
        by_step = defaultdict(list)
        for r in rows:
            by_step[r['step']].append(r)
        for step, rs in sorted(by_step.items()):
            (j, jci), (e, eci) = ci([r['judge_score'] for r in rs]), ci([r['exact'] for r in rs])
            scores['R1-R2'].setdefault(task, {})[step] = {'n': len(rs), 'judge': j, 'judge_ci': jci, 'exact': e, 'exact_ci': eci}
            print(f'| {task} | {step} | {len(rs)} | {j} {jci} | {e} {eci} |')

    print('\n| task | episodes | success (%) | mean trials |\n|---|---:|---|---|')
    for task in SIM_TASKS + ['R3-1-oracle', 'R3-2-oracle']:
        res = [json.loads(p.read_text()) for p in sorted((root / task).glob('*/result.json'))]
        if not res:
            continue
        s, sci = ci([r['success'] for r in res])
        out = {'episodes': len(res), 'success': s, 'success_ci': sci}
        trials = ''
        if task.startswith(('R3-1', 'R3-2')):
            out['mean_trials'] = round(float(np.mean([r['score_trials'] for r in res])), 2)
            trials = str(out['mean_trials'])
        scores['R3'][task] = out
        print(f'| {task} | {len(res)} | {s} {sci} | {trials} |')

    (root / 'scores.json').write_text(json.dumps(scores, indent=1) + '\n')
    print(f'\nwrote {root / "scores.json"}')


if __name__ == '__main__':
    main()
