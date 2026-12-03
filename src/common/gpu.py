"""GPU selection on a machine shared with other users.

Policy: prefer GPUs without any running process; when fewer than requested are idle, add the least-loaded
busy ones that still have enough free memory. A GPU is selected per worker with CUDA_VISIBLE_DEVICES, and a
worker never claims more than a fraction of the memory that is free, so a neighbour's job keeps headroom.
"""
import subprocess
import time

import torch


def _query(fields, kind="gpu"):
    out = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [[cell.strip() for cell in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def pick_gpus(max_gpus=8, min_free_gb=22):
    """Indices of the GPUs to use, best first (idle cards, then the busy ones with the most free memory)."""
    busy = {row[0] for row in _query("gpu_uuid", kind="compute-apps")}
    ranked = []
    for index, uuid, used, total, util in _query("index,uuid,memory.used,memory.total,utilization.gpu"):
        free_gb = (float(total) - float(used)) / 1024
        if free_gb >= min_free_gb:
            ranked.append((uuid in busy, -free_gb, float(util), int(index)))
    return [index for *_, index in sorted(ranked)[:max_gpus]]


def limit_memory(max_gb=40.0, share_of_free=0.6):
    """Cap this process at `max_gb`, and at `share_of_free` of what is free right now on a shared card."""
    free, total = torch.cuda.mem_get_info()
    cap = min(max_gb * 2 ** 30, share_of_free * free)
    torch.cuda.set_per_process_memory_fraction(cap / total)
    return cap / 2 ** 30


def wait_for_headroom(need_gb=4.0, poll=20):
    """Block while the card has less than `need_gb` free beyond what this process already holds."""
    while torch.cuda.mem_get_info()[0] < need_gb * 2 ** 30:
        torch.cuda.empty_cache()
        time.sleep(poll)
