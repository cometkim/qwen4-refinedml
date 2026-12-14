"""Unit tests for the long-context prefill slicing used by `p4_loop_diag.py`."""

from __future__ import annotations

import pytest

from refinedml.eval.scripts.p4_loop_diag import _prefill_slices


@pytest.mark.parametrize(
    ("n_tokens", "chunk"),
    [(1, 0), (11_000, 0), (1, 2048), (1000, 2048), (2048, 2048), (2049, 2048), (65536, 2048), (65533, 2048), (70_001, 2048)],
)
def test_prefill_slices_cover_every_token_exactly_once_in_order(n_tokens: int, chunk: int) -> None:
    # A dropped or repeated token would silently corrupt the cached prefill, so coverage must be exact.
    seen = [i for s, e in _prefill_slices(n_tokens, chunk) for i in range(s, e)]
    assert seen == list(range(n_tokens))


def test_prefill_slices_last_slice_is_a_full_chunk() -> None:
    # `uniq160` reads the router's last <=160 tokens of the final forward call: that call must be exactly `chunk`.
    spans = _prefill_slices(70_001, 2048)
    assert all(e - s <= 2048 for s, e in spans)
    assert spans[-1] == (70_001 - 2048, 70_001)


def test_prefill_slices_without_chunk_is_one_full_forward() -> None:
    assert _prefill_slices(11_000, 0) == [(0, 11_000)]
    assert _prefill_slices(11_000, -1) == [(0, 11_000)]
