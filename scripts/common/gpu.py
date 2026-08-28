from __future__ import annotations

import gc
import torch


def clear_gpu() -> None:
    gc.collect()
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    sync_gpus()


def sync_gpus() -> None:
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def reset_peak_memory() -> None:
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def memory_snapshot(prefix: str = "loaded") -> dict[str, float]:
    out: dict[str, float] = {}
    total_allocated = total_reserved = total_peak = 0.0
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 2**30
        reserved = torch.cuda.memory_reserved(i) / 2**30
        peak = torch.cuda.max_memory_allocated(i) / 2**30
        out[f"{prefix}_gpu_{i}_allocated_gib"] = allocated
        out[f"{prefix}_gpu_{i}_reserved_gib"] = reserved
        out[f"{prefix}_gpu_{i}_peak_allocated_gib"] = peak
        total_allocated += allocated
        total_reserved += reserved
        total_peak += peak
    out[f"{prefix}_total_allocated_gib"] = total_allocated
    out[f"{prefix}_total_reserved_gib"] = total_reserved
    out[f"{prefix}_total_peak_allocated_gib"] = total_peak
    return out
