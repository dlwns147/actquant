"""Pinned host copies without the caching allocator's power-of-two waste (2026-10-02)."""
import torch

PIN_BIN = 1 << 30          # bytes per pinned buffer (a power of two: the allocator rounds nothing off it)


def pinned_pack(sds, bin_bytes=PIN_BIN):
    """Copy a list of state dicts into pinned CPU memory as views into a few 1 GB pinned buffers.

    PyTorch's caching host allocator rounds EVERY pinned allocation up to a power of two, so pinning a
    model tensor by tensor costs up to ~2x (Qwen2.5-7B: AWQTableModel's 12.2 GB FP16 master became 24 GB
    of pinned shared memory per worker; seven workers exhausted a 250 GB node and stalled the search
    master for an hour). First-fit packing into power-of-two bins wastes only the bins' tails."""
    al = lambda n: -(-n // 64) * 64                         # 64-byte aligned offsets (any dtype view is legal)
    items = [(i, k, v) for i, sd in enumerate(sds) for k, v in sd.items()]
    bins, place = [], []                                    # bins: [capacity, used]; place: (bin, offset)
    for _, _, v in items:
        nb = al(v.numel() * v.element_size())
        j = next((j for j, b in enumerate(bins) if b[1] + nb <= b[0]), None)
        if j is None:
            bins.append([max(bin_bytes, 1 << (nb - 1).bit_length()), 0]); j = len(bins) - 1
        place.append((j, bins[j][1])); bins[j][1] += nb
    bufs = [torch.empty(min(c, 1 << (u - 1).bit_length()), dtype=torch.uint8, pin_memory=True)
            for c, u in bins]                               # a part-filled bin shrinks to the power of two it needs
    out = [dict() for _ in sds]
    for (i, k, v), (j, off) in zip(items, place):
        nb = v.numel() * v.element_size()
        t = bufs[j][off:off + nb].view(v.dtype).view(v.shape)
        t.copy_(v.detach())
        out[i][k] = t
    return out
