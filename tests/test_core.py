import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from anchorcredit.advantages import component_advantages, finalize_credit, group_standardize
from anchorcredit.attention import capture_sparse_attention_rows, compute_sparse_attention_rows, SparseAttentionRows
from anchorcredit.routing import route_credit, select_components
from helpers import fixture_inputs


GOLDEN = json.loads((Path(__file__).parent / 'fixtures/routing_reference.json').read_text())


def test_reference_exercises_all_formal_branches():
    assert set(GOLDEN['observed_branch_counts']) == {'single', 'multi_same_sign', 'multi_sign_conflict', 'fallback'}
    assert all(count > 0 for count in GOLDEN['observed_branch_counts'].values())


@pytest.mark.parametrize('record', GOLDEN['cases'], ids=lambda r: str(r['seed']))
def test_original_implementation_parity(record):
    args = fixture_inputs(record['seed'])
    before = args[-1].clone()
    actual = route_credit(*args)
    torch.testing.assert_close(actual, torch.tensor(record['credit']), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(args[-1], before)
    # Dense and sparse row storage must produce the same routed credit.
    n = args[0].shape[1]
    sparse = SparseAttentionRows(args[2][1], torch.arange(n)[None], torch.ones(1, n, dtype=torch.bool), 1)
    sparse_args = (*args[:2], sparse, *args[3:])
    torch.testing.assert_close(route_credit(*sparse_args), actual)


@pytest.mark.parametrize('shares,expected', [({0: 1.0}, []), ({0: .5, 1: .5}, []),
                                           ({0: .75, 1: .25}, [0]),
                                           ({0: .45, 1: .45, 2: .1}, [0, 1])])
def test_gate(shares, expected):
    assert select_components(shares) == expected


def test_group_and_length_weighted_calibration():
    values = torch.tensor([1., 2., 3., 5.])
    expected = values.view(2, 2)
    expected = ((expected - expected.mean(1, keepdim=True)) / (expected.std(1, keepdim=True) + 1e-6)).flatten()
    torch.testing.assert_close(group_standardize(values, 2), expected)
    mask = torch.tensor([[1., 0., 0.], [1., 1., 0.], [1., 1., 1.], [1., 0., 0.]])
    actual = component_advantages({'a': values}, [['a']], 2, mask)[:, 0]
    w = mask.sum(1)
    mean = (expected * w).sum() / w.sum()
    var = ((expected - mean).square() * w).sum() / w.sum()
    torch.testing.assert_close(actual, (expected - mean) / (var + 1e-8).sqrt())
    result = finalize_credit(actual[:, None].expand_as(mask), mask, 2.)
    assert torch.all(result[mask == 0] == 0)
    assert result.abs().max() <= 2


def test_sparse_qk_matches_dense_causal_gqa():
    torch.manual_seed(42)
    q, k = torch.randn(2, 4, 9, 6), torch.randn(2, 2, 9, 6)
    anchors = torch.zeros(2, 9, dtype=torch.bool)
    anchors[:, 6:8] = True
    valid = torch.ones_like(anchors)
    rows, positions, mask = compute_sparse_attention_rows(q, k, anchors, valid, 6 ** -.5)
    scores = q @ k.repeat_interleave(2, 1).transpose(-1, -2) * 6 ** -.5
    causal = torch.ones(9, 9, dtype=torch.bool).tril()
    dense = scores.masked_fill(~causal, float('-inf')).softmax(-1)
    torch.testing.assert_close(rows, dense[:, :, 6:8], atol=1e-6, rtol=1e-5)
    assert mask.all()


def test_sparse_capture_ignores_other_modules_with_matching_shape(monkeypatch):
    class Registry(dict):
        @property
        def _local_mapping(self):
            return self

    def backend(module, query, key, value, attention_mask, **kwargs):
        return value

    registry = Registry(sdpa=backend)
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils",
                        SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry))
    config = SimpleNamespace(_attn_implementation="sdpa")
    vision = SimpleNamespace(config=config)
    language = SimpleNamespace(config=config)
    model = SimpleNamespace(modules=lambda: (vision, language))
    qk = torch.randn(1, 2, 5, 4)
    anchor_mask = torch.tensor([[False, False, False, True, False]])
    key_mask = torch.ones_like(anchor_mask)
    with capture_sparse_attention_rows(
        model, anchor_mask, key_mask, allowed_modules={id(language)}
    ) as accumulator:
        assert registry["sdpa"](vision, qk, qk, qk, None) is qk
        assert accumulator.finalize() is None
        assert registry["sdpa"](language, qk, qk, qk, None) is qk
    result = accumulator.finalize()
    assert result.layer_count == 1
    expected, _, _ = compute_sparse_attention_rows(qk, qk, anchor_mask, key_mask, 0.5)
    torch.testing.assert_close(result.rows, expected)
    assert registry["sdpa"] is backend
