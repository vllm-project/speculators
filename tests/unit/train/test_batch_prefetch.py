import pytest

from speculators.train.trainer import _PrefetchedBatches


def test_prefetch_preserves_order_and_completes():
    items = list(range(10))
    prefetched = _PrefetchedBatches(iter(items), depth=2)
    try:
        assert list(prefetched) == items
    finally:
        prefetched.close()


def test_prefetch_reraises_producer_error():
    def batches():
        yield 1
        raise RuntimeError("boom")

    prefetched = _PrefetchedBatches(batches(), depth=1)
    try:
        assert next(prefetched) == 1
        with pytest.raises(RuntimeError, match="boom"):
            next(prefetched)
    finally:
        prefetched.close()


def test_prefetch_close_is_idempotent():
    prefetched = _PrefetchedBatches(iter(range(100)), depth=2)
    assert next(prefetched) == 0
    prefetched.close()
    prefetched.close()
