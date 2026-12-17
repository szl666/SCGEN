import hashlib
from functools import lru_cache
from pathlib import Path

FIRE_SOURCES = {
    name: hashlib.sha256((Path(__file__).parent / "fire" / name).read_bytes()).hexdigest()
    for name in ("batched.py", "device_bridge.py")
}


@lru_cache(maxsize=1)
def fire_types():
    from .fire.batched import BatchedFIRE
    from .fire.device_bridge import DeviceBridge

    return BatchedFIRE, DeviceBridge


def _sync(device):
    if str(device).startswith("cuda:"):
        import torch

        torch.cuda.synchronize(device)
