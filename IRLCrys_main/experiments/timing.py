"""Shared wall-clock measurement and CUDA peak-memory helpers."""
from time import perf_counter


def boundary(torch, device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def reset_peak(torch, device):
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(torch, device):
    if torch.device(device).type != "cuda":
        return {}
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
