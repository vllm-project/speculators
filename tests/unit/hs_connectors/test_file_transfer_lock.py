import fcntl
import subprocess
import time

import torch
from hs_connectors.transfer import _load_hs_file, wait_for_lock
from safetensors.torch import save_file


def test_wait_for_lock_uses_sub_10ms_poll_interval(monkeypatch, tmp_path):
    lock_path = tmp_path / "hs.lock"
    lock_path.write_text("")
    fd = lock_path.open("r+")
    fcntl.flock(fd, fcntl.LOCK_EX)
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        fcntl.flock(fd, fcntl.LOCK_UN)

    monkeypatch.setattr("hs_connectors.transfer.time.sleep", fake_sleep)
    wait_for_lock(str(lock_path))
    fd.close()
    assert sleeps and sleeps[0] <= 0.005


def test_load_hs_file_waits_for_writer_lock(tmp_path):
    path = tmp_path / "hs.safetensors"
    lock_path = tmp_path / "hs.safetensors.lock"
    lock_path.write_text("")
    expected = {"hidden_states": torch.arange(8, dtype=torch.float32).reshape(2, 4)}
    save_file(expected, str(path))

    holder = subprocess.Popen(["flock", "-x", str(lock_path), "sleep", "0.05"])
    time.sleep(0.01)  # let the holder acquire the lock before timing the read
    start = time.monotonic()
    try:
        loaded = _load_hs_file(path)
    finally:
        holder.wait()
    assert time.monotonic() - start < 0.09
    assert torch.equal(loaded["hidden_states"], expected["hidden_states"])
