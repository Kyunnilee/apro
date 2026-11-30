"""Shared paths (apro_data/, outputs/), the task lists, and the dataset loader load_task(task).
"""
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]       # the repo root (src/eval/utils.py)
DATA = ROOT / 'apro_data'            # the Hugging Face dataset, downloaded (README)
OUTPUTS = ROOT / 'outputs'

QA_TASKS = ['R1-1', 'R1-2', 'R1-3', 'R1-4', 'R2-1', 'R2-2', 'R2-3']
SIM_TASKS = ['R3-1', 'R3-2', 'R3-3-sharpa', 'R3-3-franka', 'R3-4']


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows))


def load_task(task, data_dir=DATA):
    """the task's items from <data_dir>/data/<task>.parquet; each step's (R1 / R2) or the row's (R3) `images` become the
    image bytes, `answer` and `scene` are decoded from JSON where they are JSON"""
    rows = pq.read_table(Path(data_dir) / 'data' / f'{task}.parquet').to_pylist()
    for r in rows:
        files = {im['path']: im['bytes'] for im in r['images']}
        r['images'] = list(files.values())
        for s in r.get('steps') or []:
            s['images'] = [files[n] for n in s['images']]
        if task in ('R1-1', 'R2-2'):
            r['answer'] = json.loads(r['answer'])
        if 'scene' in r:
            r['scene'] = json.loads(r['scene'])
    return rows


def slug(model):
    """output folder name of a model id, e.g. google/gemini-4-argon -> google_gemini-4-argon"""
    return re.sub(r'[^A-Za-z0-9._-]+', '_', model)
