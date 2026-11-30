"""Query a model on the R1 / R2 tasks: every evidence step of every item, one request each.

    python src/eval/generate_response.py --model google/gemini-4-argon [--tasks R1-1 R2-1] [--steps 1]

Writes outputs/<model>/<task>.jsonl; a rerun skips rows that already have a response.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from models import ask
from utils import DATA, OUTPUTS, QA_TASKS, load_task, read_jsonl, slug, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--tasks', nargs='+', default=QA_TASKS, choices=QA_TASKS)
    ap.add_argument('--steps', nargs='+', type=int, help='evidence steps to run (default: all)')
    ap.add_argument('--max-tokens', type=int, help='default 8192 (Qwen3.5: 32768)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--data-dir', default=DATA, type=Path)
    ap.add_argument('--output-dir', default=OUTPUTS, type=Path)
    a = ap.parse_args()
    max_tokens = a.max_tokens or (32768 if 'qwen3.5' in a.model.lower() else 8192)

    for task in a.tasks:
        out = a.output_dir / slug(a.model) / f'{task}.jsonl'
        done = {(r['id'], r['step']): r for r in read_jsonl(out) if r.get('response') is not None}
        jobs = [(item, s) for item in load_task(task, a.data_dir) for s in item['steps']
                if not a.steps or s['step'] in a.steps]

        def run(job):
            item, s = job
            if (item['id'], s['step']) in done:
                return done[(item['id'], s['step'])]
            r = ask(a.model, s['prompt'], s['images'], max_tokens=max_tokens)
            return {'id': item['id'], 'task': task, 'step': s['step'], 'step_name': s['name'], 'answer': item['answer'],
                    **({'scored_entrances': s['scored_entrances']} if 'scored_entrances' in s else {}),
                    'response': r['text'], 'reasoning': r['reasoning'], 'finish_reason': r['finish_reason'],
                    'usage': r['usage'], 'error': r['error']}

        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(run, jobs))
        write_jsonl(out, rows)
        missing = sum(r['response'] is None for r in rows)
        print(f'{task}: {len(rows)} responses -> {out}' + (f' ({missing} without a reply)' if missing else ''))


if __name__ == '__main__':
    main()
