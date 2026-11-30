"""Run a model on an R3 task: one closed-loop MuJoCo episode per scene.

    MUJOCO_GL=egl python src/simulation/run_episode.py --model google/gemini-4-argon --task R3-1 [--ids ...] [--oracle]

Writes outputs/<model>/<task>[-oracle]/<id>/ (log.jsonl, images, result.json); finished episodes are skipped.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'eval'))
from models import ask  # noqa: E402
from utils import DATA, OUTPUTS, SIM_TASKS, load_task, slug  # noqa: E402

MAX_TOKENS = 32768            # per reply, reasoning included


class APIError(RuntimeError):
    pass


def make_policy(model, retries):
    """policy(prompt, images) -> reply text. A reply that is empty or failed is asked again `retries` times; an API error
    that persists stops the episode, a reply cut off at the token cap is returned as None (the task counts it)."""
    def policy(prompt, images):
        for _ in range(retries + 1):
            r = ask(model, prompt, images, max_tokens=MAX_TOKENS)
            if r['text'] is not None and not r['error'] and r['finish_reason'] != 'error':
                return r['text']
        if r['finish_reason'] == 'length':
            return None
        if retries:
            raise APIError(r['error'] or r['finish_reason'])
        return None
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--task', required=True, choices=SIM_TASKS)
    ap.add_argument('--ids', nargs='+', help='scene ids (default: all)')
    ap.add_argument('--oracle', action='store_true',
                    help="R3-1 / R3-2: the oracle prompt (prompt_oracle), which gives the objects' hidden properties")
    ap.add_argument('--data-dir', default=DATA, type=Path)
    ap.add_argument('--output-dir', default=OUTPUTS, type=Path)
    a = ap.parse_args()
    if a.oracle and a.task not in ('R3-1', 'R3-2'):
        ap.error('--oracle is for R3-1 and R3-2')

    if a.task == 'R3-1':
        import seesaw_env as T
    elif a.task == 'R3-2':
        import push_env as T
    else:
        import tool_tasks as T
    # the tool agent re-asks an empty or cut-off reply itself (with a note), so its policy does not retry
    policy = make_policy(a.model, retries=0 if a.task.startswith('R3-3') or a.task == 'R3-4' else 2)
    root = a.output_dir / slug(a.model) / (a.task + ('-oracle' if a.oracle else ''))

    for row in load_task(a.task, a.data_dir):
        if a.ids and row['id'] not in a.ids:
            continue
        out = root / row['id']
        if (out / 'result.json').exists():
            continue
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        try:
            if a.task in ('R3-1', 'R3-2'):
                res = T.run_episode(row, out, policy, oracle=a.oracle)
            else:
                res = T.run_episode(row, out, policy)
        except APIError as e:
            print(f"{row['id']}: API error ({e}); no result written")
            continue
        res['model'] = a.model
        (out / 'result.json').write_text(json.dumps(res, indent=1) + '\n')
        print(f"{row['id']}: {'success' if res['success'] else 'fail'}"
              + (f", {res['trials']} trials" if 'trials' in res else f", {res['rounds']} rounds"), flush=True)


if __name__ == '__main__':
    main()
