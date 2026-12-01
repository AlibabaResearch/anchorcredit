"""Deterministic synthetic inputs, with no private examples or checkpoints."""
import re

import torch


class TinyTokenizer:
    is_fast = True
    all_special_ids = []

    def __init__(self):
        self.tokens = ['<pad>']

    def __call__(self, text, **kwargs):
        matches = list(re.finditer(r'<think>|</think>|[\s\S]', text))
        for match in matches:
            if match.group() not in self.tokens:
                self.tokens.append(match.group())
        return {'input_ids': [self.tokens.index(m.group()) for m in matches],
                'offset_mapping': [(m.start(), m.end()) for m in matches]}

    def decode(self, ids, **kwargs):
        return ''.join(self.tokens[int(i)] for i in ids)


TEXTS = [
    '<think>Light material. Large package.\n\nFoldable.</think>{"weight":12,"length":2,"width":3,"fold":true}',
    '{"weight":12,"length":2,"width":3,"fold":false}',
    '<think>Short.</think>{"weight":12,"fold":true}',
    '<think>Some detailed reasoning here. More reasoning.</think>{"weight":12}',
    '<think>Several sentences.\n\nA second sentence.</think>malformed',
    '</think>Explicit reasoning follows. Then another sentence.{"weight":12,"length":2,"width":3,"fold":true}',
]
COMPONENTS = [('Weight', ['weight'], ['weight']), ('Size', ['length', 'width'], ['length', 'width']),
              ('Fold', ['fold'], ['fold'])]


def fixture_inputs(seed):
    tokenizer = TinyTokenizer()
    text = TEXTS[seed % len(TEXTS)]
    ids = torch.tensor([[0, 0, *tokenizer(text)['input_ids'], 0]])
    mask = torch.zeros_like(ids)
    mask[:, 2:-1] = 1
    generator = torch.Generator().manual_seed(seed)
    n = ids.shape[1]
    attention = torch.rand((1, 2, n, n), generator=generator)
    # Exercise eligible, conflict and fallback cases deterministically.
    from anchorcredit.anchors import find_dim_spans
    spans = find_dim_spans(ids[0], 2, n - 3, tokenizer, ['weight', 'length', 'width', 'fold']) or {}
    factors = ([8, 1, 1], [4, 4, 0.1], [1, 1, 1])[(seed // len(TEXTS)) % 3]
    for k, (_, _, fields) in enumerate(COMPONENTS):
        for field in fields:
            if field in spans:
                start, end = spans[field]
                attention[:, :, start:end] *= factors[k]
    advantages = torch.tensor([[1.5, -0.7 if (seed // 18) % 2 else 0.7, -1.0]])
    if seed % 7 == 0:
        advantages[0, 1] = float('nan')
    fallback = torch.full((1, n - 1), -0.25)
    return ids, mask, (None, attention), tokenizer, COMPONENTS, advantages, fallback
