"""One offline Canto instance per Pi session. stdin/stdout carry JSON lines only."""

import base64
import json
import runpy
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np


# Varying chunk lengths can leave many GiB of unused Metal buffers per Pi session.
# This limits the reusable cache, not active model or inference memory.
mx.set_cache_limit(256 * 1024 * 1024)
runtime = runpy.run_path(str(Path.cwd() / 'main.py'))
model = runtime['load_model']()


def pack(vector):
    if vector.shape != (1024,) or not np.isfinite(vector).all():
        raise ValueError('Invalid Canto embedding')
    return base64.b64encode(vector.astype('<f4', copy=False)).decode('ascii')


def chunks(path, text):
    # Use character offsets, not decoded token slices: multibyte characters can
    # span tokens. Each chunk keeps its original 1-based source line range.
    header = f'# file: {path[-96:]}\n'
    offsets = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
    start = pos = 0
    line = 1
    while pos < len(offsets):
        stop = min(len(offsets), pos + 384)
        end = offsets[stop][0] if stop < len(offsets) else len(text)
        if end < len(text):
            split = text.rfind('\n', (start + end) // 2, end)
            if split >= 0:
                end = split + 1
        # Reserve one token for EOS; include the path in the same budget.
        while len(model.tokenizer(header + text[start:end], add_special_tokens=False)['input_ids']) > 511:
            end = (start + end) // 2
        if end <= start:
            raise ValueError(f'Cannot split {path} within the token budget')
        body = text[start:end]
        if body.strip():
            yield {'line': line, 'end': line + body.rstrip('\n').count('\n'), 'body': body}, header + body
        line += body.count('\n')
        start = end
        while pos < len(offsets) and offsets[pos][0] < start:
            pos += 1


def handle(request):
    if request['op'] == 'query':
        return pack(model.encode_queries([request['query']], refine=True)[0])
    if request['op'] == 'documents':
        parts = list(chunks(request['path'], request['text']))
        vectors = model.encode_documents([doc for _, doc in parts])
        return [dict(info, vector=pack(v)) for (info, _), v in zip(parts, vectors, strict=True)]
    if request['op'] == 'rerank':
        return model.rerank(request['query'], request['docs'], bi_scores=request['scores'])
    raise ValueError('Unknown Canto operation')


for line in sys.stdin:
    try:
        print(json.dumps({'result': handle(json.loads(line))}, allow_nan=False))
    except Exception as exc:
        print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}))
