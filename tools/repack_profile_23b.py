#!/usr/bin/env python3
"""Round 15 (ASK D): 2.3B-aware heterogeneous byte-packed VRAM slot allocator.
Re-allocates a fixed VRAM byte budget (default 6.63 GiB) across the 48 layers of Swift-1.5
by greedy marginal CPU time saved per VRAM byte:
    gain(l, rank) = hit_count(l, expert) * cpu_us_per_miss(l) * unshielded_factor(l) / blob_bytes(l)
where unshielded_factor(l) = 1.0 for l in 0..23 and 0.715 for l in 24..47 (measured from rr_stats: -28.5%).
"""
import argparse
import heapq
import numpy as np

N_LAYERS  = 48
N_EXPERTS = 512

def allocate_heterogeneous_slots(
    freq_table: np.ndarray,      # shape (48, 512): routed activation counts from routing trace
    blob_bytes: np.ndarray,      # shape (48,): exact aligned byte size of 1 expert blob in layer l
    vram_budget_bytes: int = int(6.63 * (1 << 30)),
    min_slots_per_layer: int = 32,
    max_slots_per_layer: int = 192,
    shield_factor_deep: float = 0.715, # 1.0 - 0.285 (measured 2.3B miss deletion on L24..47)
):
    assert freq_table.shape == (N_LAYERS, N_EXPERTS)
    assert blob_bytes.shape == (N_LAYERS,)

    # Sort experts descending by frequency within each layer
    sorted_idx  = np.argsort(-freq_table, axis=1)
    sorted_freq = np.take_along_axis(freq_table, sorted_idx, axis=1).astype(np.float64)

    # DDR4-bound CPU time per miss scales linearly with blob_bytes(l) (64.5 us at 1.66 MiB average)
    # CPU_us(l) is proportional to blob_bytes(l) on the DDR4 roof (23.5 GB/s) for the transfer part,
    # while the fixed AVX2 decode overhead (~18 us) favors packing MORE smaller-blob experts (IQ2_XXS/Q2_0)!
    cpu_us = 18.0 + 46.5 * (blob_bytes / (1.66 * 1048576.0))
    unshielded = np.array([1.0 if l < 24 else shield_factor_deep for l in range(N_LAYERS)], dtype=np.float64)

    slots_per_layer = np.full(N_LAYERS, min_slots_per_layer, dtype=np.int32)
    used_bytes = int(np.sum(slots_per_layer * blob_bytes))
    if used_bytes > vram_budget_bytes:
        raise ValueError(f"min_slots_per_layer requires {used_bytes / 2**30:.2f} GiB > budget")

    # Max-heap of (-marginal_us_per_byte, layer, next_rank)
    heap = []
    for l in range(N_LAYERS):
        r = int(slots_per_layer[l])
        if r < max_slots_per_layer:
            score = (sorted_freq[l, r] * cpu_us[l] * unshielded[l]) / float(blob_bytes[l])
            heapq.heappush(heap, (-score, l, r))

    while heap:
        neg_score, l, r = heapq.heappop(heap)
        b = int(blob_bytes[l])
        if used_bytes + b > vram_budget_bytes:
            continue
        slots_per_layer[l] = r + 1
        used_bytes += b
        if r + 1 < max_slots_per_layer:
            next_score = (sorted_freq[l, r + 1] * cpu_us[l] * unshielded[l]) / float(blob_bytes[l])
            heapq.heappush(heap, (-next_score, l, r + 1))

    total_slots = int(np.sum(slots_per_layer))
    print(f"Allocated {total_slots} total VRAM slots ({total_slots / N_LAYERS:.1f} avg/layer) "
          f"in {used_bytes / 2**30:.3f} GiB (L0..23 avg: {np.mean(slots_per_layer[:24]):.1f}, "
          f"L24..47 avg: {np.mean(slots_per_layer[24:]):.1f})")
    return slots_per_layer, sorted_idx

if __name__ == "__main__":
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, help="routing trace .npy (48, 512) activation counts")
    ap.add_argument("--blobs", required=True, help="blob_bytes .npy (48,)")
    args = ap.parse_args()
    freq = np.load(args.trace)
    blobs = np.load(args.blobs)
    allocate_heterogeneous_slots(freq, blobs)
