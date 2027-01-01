import contextlib
import os

import torch

from speculators.data_generation.logging_utils import PipelineLogger

log = PipelineLogger(__name__)


# Based on vLLM's util with the same name
@contextlib.contextmanager
def set_default_torch_num_threads(num_threads: int | None = None):
    """
    Sets the default number of threads for PyTorch to the given value.

    `None` means using the value of the environment variable `OMP_NUM_THREADS`
    (or `1` if that is not available).
    """
    if num_threads is None:
        num_threads = 1

        try:
            env_threads = int(os.environ["OMP_NUM_THREADS"])
        except KeyError:
            log.debug(
                f"OMP_NUM_THREADS is not set; "
                f"defaulting Torch threads to {num_threads}.",
            )
        except ValueError:
            log.warning(
                f"OMP_NUM_THREADS is invalid; "
                f"defaulting Torch threads to {num_threads}.",
            )
        else:
            if env_threads <= 0:
                log.warning(
                    f"OMP_NUM_THREADS is invalid ({env_threads} <= 0); "
                    f"defaulting Torch threads to {num_threads}.",
                )
            else:
                num_threads = env_threads
    elif (
        isinstance(num_threads, bool)
        or not isinstance(num_threads, int)
        or num_threads <= 0
    ):
        raise ValueError(
            f"num_threads must be a positive integer, got {num_threads!r}."
        )

    old_num_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)

    try:
        yield
    finally:
        torch.set_num_threads(old_num_threads)
