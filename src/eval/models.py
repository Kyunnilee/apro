"""One call to an OpenAI-compatible endpoint (OpenRouter by default, or a local vLLM server), with the paper's settings.

    export OPENROUTER_API_KEY=...                   # or: export APRO_BASE_URL=http://localhost:8000/v1

ask(model, prompt, images) sends the text, then the images, and returns the reply.
"""
import base64
import os
import time
from pathlib import Path

import requests

BASE_URL = os.environ.get('APRO_BASE_URL', 'https://openrouter.ai/api/v1')
API_KEY = os.environ.get('OPENROUTER_API_KEY') or os.environ.get('OPENAI_API_KEY', 'EMPTY')

# Model settings used in the paper
DEFAULT = {'temperature': 0}
QWEN35 = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 1.5, 'repetition_penalty': 1.0}


def sampling(model):
    return QWEN35 if 'qwen3.5' in model.lower() else DEFAULT


def image_part(image):
    """an image file path or the image's bytes (PNG or JPEG)"""
    data = image if isinstance(image, bytes) else Path(image).read_bytes()
    mime = 'image/png' if data[:4] == b'\x89PNG' else 'image/jpeg'
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,' + base64.b64encode(data).decode()}}


def ask(model, prompt, images=(), max_tokens=8192, retries=2):
    """Send the text, then the images in order. Returns {text, reasoning, usage, finish_reason, error}.
    A transport error (no reply) is retried; a reply is never re-asked."""
    content = [{'type': 'text', 'text': prompt}] + [image_part(p) for p in images]
    body = {'model': model, 'messages': [{'role': 'user', 'content': content}], 'max_tokens': max_tokens, **sampling(model)}
    err = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(f'{BASE_URL}/chat/completions', json=body, timeout=3600,
                              headers={'Authorization': f'Bearer {API_KEY}'})
            d = r.json()
            if r.status_code >= 500 or r.status_code in (408, 429):
                raise RuntimeError(f'HTTP {r.status_code}: {str(d)[:300]}')
            if 'choices' not in d:
                return {'text': None, 'reasoning': None, 'usage': None, 'finish_reason': None, 'error': str(d.get('error', d))}
            c = d['choices'][0]
            msg = c.get('message') or {}
            return {'text': msg.get('content'), 'reasoning': msg.get('reasoning') or msg.get('reasoning_content'),
                    'usage': d.get('usage'), 'finish_reason': c.get('finish_reason'), 'error': None}
        except (requests.RequestException, ValueError, RuntimeError) as e:
            err = str(e)
            time.sleep(5 * (attempt + 1))
    return {'text': None, 'reasoning': None, 'usage': None, 'finish_reason': None, 'error': err}
