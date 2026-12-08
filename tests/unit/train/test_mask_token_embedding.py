import logging

import pytest
import torch

from speculators.train.utils import warn_if_mask_token_embedding_is_dead


def test_dead_mask_token_embedding_row_warns(caplog):
    embedding_weight = torch.randn(16, 8)
    embedding_weight[3] = 0.0

    with caplog.at_level(logging.WARNING):
        assert warn_if_mask_token_embedding_is_dead(embedding_weight, 3)

    assert "mask_token_id=3" in caplog.text
    assert "may be untrained" in caplog.text


def test_live_mask_token_embedding_row_does_not_warn(caplog):
    embedding_weight = torch.randn(16, 8)

    with caplog.at_level(logging.WARNING):
        assert not warn_if_mask_token_embedding_is_dead(embedding_weight, 3)

    assert caplog.text == ""


@pytest.mark.parametrize("mask_token_id", [-1, 16])
def test_mask_token_embedding_row_out_of_range_raises(mask_token_id):
    embedding_weight = torch.randn(16, 8)

    with pytest.raises(ValueError, match="within the embedding vocabulary"):
        warn_if_mask_token_embedding_is_dead(embedding_weight, mask_token_id)


def test_meta_embedding_weight_is_skipped():
    embedding_weight = torch.empty(16, 8, device="meta")

    assert not warn_if_mask_token_embedding_is_dead(embedding_weight, 3)
