"""Read the answer out of every R1 / R2 response, by exact matching and by an LLM judge (Gemini 2.5 Flash).

    python src/eval/extract_answer.py --model google/gemini-4-argon [--judge <model> | --no-judge]

Adds pred, exact and judge_score to outputs/<model>/<task>.jsonl.
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from models import ask
from utils import DATA, OUTPUTS, QA_TASKS, load_task, read_jsonl, slug, write_jsonl

KEY = {'R1-1': 'ranking', 'R2-3': 'band'}                     # every other task replies {"answer": ...}
ALLOWED = {'R1-2': set('ABCD'), 'R1-3': {'YES', 'NO'}, 'R1-4': {'YES', 'NO'}, 'R2-1': {'LEFT', 'RIGHT', 'BALANCED'},
           'R2-3': set('ABCDEFGH')}
SYNONYMS = {'R2-1': {'LEVEL': 'BALANCED', 'BALANCE': 'BALANCED', 'EVEN': 'BALANCED', 'NEITHER': 'BALANCED',
                     'LEFT SIDE': 'LEFT', 'RIGHT SIDE': 'RIGHT', 'LEFT SIDE DOWN': 'LEFT', 'RIGHT SIDE DOWN': 'RIGHT'}}


# ------------------------------------------------------------------------------------------------ exact match
def json_objects(text):
    """flat JSON objects in the text, last first"""
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', text or '', re.S))):
        try:
            yield json.loads(m.group(0))
        except json.JSONDecodeError:
            continue


def parse(task, text):
    """the answer in the reference's form, or None"""
    if task == 'R2-2':                                         # {"A": <bin>, "B": <bin>, ...}
        for o in json_objects(text):
            try:
                o = {str(k).strip().upper(): int(b) for k, b in o.items()}
            except (AttributeError, TypeError, ValueError):
                continue
            if 'A' in o:
                return o
        return None
    key = KEY.get(task, 'answer')
    v = next((o[key] for o in json_objects(text) if isinstance(o, dict) and key in o), None)
    if task == 'R1-1':
        return [str(x).strip().upper() for x in v] if isinstance(v, list) else None
    if v is None:
        return None
    v = str(v).strip().upper()
    v = SYNONYMS.get(task, {}).get(v, v)
    return v if v in ALLOWED[task] else None


def norm(task, ans):
    if task == 'R1-1':
        return [str(x).upper() for x in ans]
    if task == 'R2-2':
        return {str(k).upper(): int(b) for k, b in ans.items()}
    return str(ans).upper()


def score(task, pred, ans, scored_entrances=None):
    """1 / 0; R2-2: the share of the scored entrances whose bin is right"""
    if task == 'R2-2':
        ref = norm(task, ans)
        ents = scored_entrances or list(ref)
        return sum((pred or {}).get(e) == ref[e] for e in ents) / len(ents)
    return float(pred is not None and pred == norm(task, ans))


# ------------------------------------------------------------------------------------------------ LLM judge

# prompt
RULES = {
    'R1-1': 'The answer is a ranking (list of letters). Correct only if it lists the same letters in exactly the same order.',
    'R1-2': 'The answer is one option letter. Correct only if it is the same letter.',
    'R1-3': 'The answer is yes or no. Correct only if it is the same.',
    'R1-4': 'The answer is yes or no. Correct only if it is the same.',
    'R2-1': ('The answer is one of "left" (the left side goes down), "right" (the right side goes down) or "balanced" '
             '(it settles within 3 degrees of level; "level" means balanced). Correct only if it is the same class.'),
    'R2-3': 'The answer is one band letter from A to H (where the pushed object stops). Correct only if it is the same letter.',
}
HEAD = """You grade one answer to a benchmark question. Do NOT solve the question and do not judge the reasoning: only \
read the model's final committed answer and compare it with the reference answer.

- Ignore formatting: JSON or plain text, quotes, letter case, markdown, extra words or keys are all fine.
- Use the answer the model finally commits to, not intermediate guesses it later changed.
- If the reply never commits to a final answer (cut off, still thinking, or gives several different final answers), \
{none}

The question ended with: <<<{ask}>>>
"""
JUDGE_PROMPT = HEAD + """Rule: {rule}
Reference answer: {ref}
Model reply (last part): <<<{reply}>>>

Reply with JSON only: {{"final_answer": <the model's final answer rewritten in the JSON reply format the question \
asks for, or null if there is none>, "correct": true or false}}"""

# judge prompt for plinko (only judges the same sample positions)
JUDGE_PROMPT_PLINKO = HEAD + """The answer maps each entrance letter to the bin number the ball lands in. Only these \
entrances are graded: {ents}.
Reference bins for them: {ref}
Model reply (last part): <<<{reply}>>>

Reply with JSON only: {{"final_answer": <the model's final mapping as {{"A": bin, ...}}, or null if there is none>, \
"matches": {{<each graded entrance letter>: true if the model's bin equals the reference bin, else false}}}}"""


def judge_prompt(task, row, question):
    ask_tail, reply = question[-400:], row['response'][-4000:]
    if task == 'R2-2':
        ents = row.get('scored_entrances') or list(row['answer'])
        ref = {e: b for e, b in norm(task, row['answer']).items() if e in ents}
        return JUDGE_PROMPT_PLINKO.format(none='every entrance is unmatched.', ask=ask_tail, ents=', '.join(ents),
                                          ref=json.dumps(ref), reply=reply)
    return JUDGE_PROMPT.format(none='it is incorrect.', ask=ask_tail, rule=RULES[task],
                               ref=json.dumps(norm(task, row['answer'])), reply=reply)


def read_verdict(task, text, row):
    """the judge's score (0..1), or None if its reply is unreadable"""
    o = next(iter(re.findall(r'\{.*\}', text or '', re.S)), None)
    try:
        o = json.loads(o)
    except (TypeError, json.JSONDecodeError):
        return None
    if task == 'R2-2':
        ents = row.get('scored_entrances') or list(row['answer'])
        m = {str(k).upper(): v for k, v in (o.get('matches') or {}).items()}
        return sum(m[e] for e in ents) / len(ents) if all(isinstance(m.get(e), bool) for e in ents) else None
    return float(o['correct']) if isinstance(o.get('correct'), bool) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--tasks', nargs='+', default=QA_TASKS, choices=QA_TASKS)
    ap.add_argument('--judge', default='google/gemini-2.5-flash')
    ap.add_argument('--no-judge', action='store_true', help='exact match only')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--data-dir', default=DATA, type=Path)
    ap.add_argument('--output-dir', default=OUTPUTS, type=Path)
    a = ap.parse_args()

    for task in a.tasks:
        path = a.output_dir / slug(a.model) / f'{task}.jsonl'
        rows = read_jsonl(path)
        if not rows:
            continue
        prompts = {(it['id'], s['step']): s['prompt'] for it in load_task(task, a.data_dir) for s in it['steps']}
        for r in rows:
            r['pred'] = parse(task, r['response'])
            r['exact'] = score(task, r['pred'], r['answer'], r.get('scored_entrances'))

        def judge(r):
            if a.no_judge or r['response'] is None:          # no reply: wrong, no call
                return r['exact'] if a.no_judge else 0.0, None
            if (r.get('judge') or {}).get('model') == a.judge and r.get('judge_score') is not None:
                return r['judge_score'], r['judge']           # judged before
            out = ask(a.judge, judge_prompt(task, r, prompts[(r['id'], r['step'])]))
            s = read_verdict(task, out['text'], r)
            # an unreadable judge reply keeps the exact score
            return (r['exact'] if s is None else s), {'model': a.judge, 'raw': out['text'], 'unreadable': s is None}

        with ThreadPoolExecutor(a.workers) as ex:
            for r, (s, j) in zip(rows, ex.map(judge, rows)):
                r['judge_score'], r['judge'] = s, j
        write_jsonl(path, rows)
        n = len(rows)
        print(f"{task}: exact {100 * sum(r['exact'] for r in rows) / n:.1f}%, "
              f"judge {100 * sum(r['judge_score'] for r in rows) / n:.1f}% over {n} responses")


if __name__ == '__main__':
    main()
