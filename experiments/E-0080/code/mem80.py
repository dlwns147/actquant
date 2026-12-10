"""E-0080 items 2-4: one growing pass per (KV arm, batch). At each context N: peak of the chunked prefill (1024-token calls), then
32 decode steps per state (fp32, s8ef, pace48) with peak / tokens per s / live inventory / trace of the peak, then one 928-token
prefill chunk under PACE. prog: KV4 to N/2, shrink to KV2 (transient measured), KV2 to N. Rows -> <out>/mem_<kv>_b<B>.jsonl."""
import argparse, collections, json, os, time, traceback
import torch
import packed80 as P
import arms68 as R
import statequant.patch as SP
ap = argparse.ArgumentParser()
ap.add_argument("--kv", required=True); ap.add_argument("--batch", required=True)
ap.add_argument("--ctx", default="16384,32768,65536,131072"); ap.add_argument("--out", required=True)
ap.add_argument("--wdense", action="store_true"); ap.add_argument("--steps", type=int, default=32)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
P.ext()
model, tok = R.load_model(os.environ["M4B"])
P.load_w4(model, os.environ["W4P"], packed=not a.wdense)
P.CUR["mode"] = "sdpa"
pace, pinfo = R.calibrate_pace(model, tok)
torch.cuda.empty_cache()
from common59 import wiki_paragraphs
txt = "\n".join(wiki_paragraphs("train")[:20000])
POOL = torch.tensor(tok(txt).input_ids)
CTX = [int(x) for x in a.ctx.split(",")]
MA, MM = torch.cuda.memory_allocated, torch.cuda.max_memory_allocated


def nb(x):
    return x.numel() * x.element_size()


def weights_inventory():
    d = collections.Counter(); seen = set()
    for k, m in model.named_modules():
        own = list(m.named_parameters(recurse=False)) + list(m.named_buffers(recurse=False))
        for n, t in own:
            if t is None or t.data_ptr() in seen:
                continue
            seen.add(t.data_ptr())
            if isinstance(m, P.PackedLinear):
                d["w4_codes" if n == "codes" else "w4_scale_zero_col"] += nb(t)
            elif isinstance(m, torch.nn.Linear) and a.wdense:
                d["linear_bf16"] += nb(t)
            else:
                d["embedding_head" if isinstance(m, torch.nn.Embedding) else "other_params_buffers"] += nb(t)
    return dict(d)


CATS = [("w4_unpack", ("dense", "PackedLinear")), ("state_gdn_replay", ("replay",)), ("state_pack_unpack", ("S8EF", "PaceState", "set_state")),
        ("kv_quant_append", ("append", "quant_pack", "extend", "requant")), ("kv_attention", ("chunk_attn", "kernel_attn", "attention")),
        ("gdn_rule", ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")),
        ("conv", ("causal_conv1d_forward", "causal_conv1d_fn"))]


def category(frames):
    names = [f["name"] for f in frames]
    files = [f["filename"] for f in frames]
    for c, keys in CATS:
        for k in keys:
            for n, fl in zip(names, files):
                if n == k or n.endswith("." + k):
                    if k == "dense" and "packed80" not in fl:
                        continue
                    return c
    if any("packed80" in f and n in ("get", "_enc", "_dec", "__init__", "quantize") for n, f in zip(names, files)):
        return "state_pack_unpack"
    for n, fl in zip(names, files):
        if "modeling_qwen3_5" in fl:
            return f"model:{n}"
    return "other"


def trace(fn):
    """Run fn with the allocator's event history -> bytes live at the true peak, split by what allocated them."""
    torch.cuda.synchronize(); base = MA(); torch.cuda.reset_peak_memory_stats()
    torch.cuda.memory._record_memory_history(enabled="all", context="alloc", stacks="python", max_entries=4000000)
    fn()
    torch.cuda.synchronize()
    ev = torch.cuda.memory._snapshot()["device_traces"][0]
    torch.cuda.memory._record_memory_history(enabled=None)
    pk = MM()
    cur, best, live, at = base, base, {}, {}
    i_best = -1
    for i, e in enumerate(ev):
        if e["action"] == "alloc":
            cur += e["size"]
            if cur > best:
                best, i_best = cur, i
        elif e["action"] == "free_requested":
            cur -= e["size"]
    freed_resident = 0
    for e in ev[:i_best + 1]:
        if e["action"] == "alloc":
            live[e["addr"]] = e
        elif e["action"] == "free_requested":
            if live.pop(e["addr"], None) is None:
                freed_resident += e["size"]
    c = collections.Counter()
    for e in live.values():
        c[category(e["frames"])] += e["size"]
    return dict(base=base, measured_peak=pk, replayed_peak=best, live_at_peak=dict(c), resident_freed_before_peak=freed_resident, events=len(ev))


W = weights_inventory()


def inventory(cache, ids):
    """Resident tensors at rest against the allocator."""
    torch.cuda.synchronize()
    d = dict(W); d.update(cache.inventory())
    d["misc"] = sum(nb(x) for x in (ids,) if x is not None and x.is_cuda) + sum(nb(m.cuda()) for m in pace.masks.values() if m.is_cuda)
    tot = sum(d.values())
    return dict(items=d, total=tot, allocated=MA(), unexplained=MA() - tot)


def attribution(t, inv):
    """Share of the measured peak that the inventory + the traced live workspace does not name."""
    ex = inv["total"] - t["resident_freed_before_peak"] + sum(t["live_at_peak"].values())
    return (t["measured_peak"] - ex) / t["measured_peak"]


class Pass:
    def __init__(self, kv, B):
        self.B, self.kv = B, kv
        self.cache = P.PackedCache(model, 4 if kv == "prog" else int(kv))
        off = [(b * 137771) % (len(POOL) - 1) for b in range(B)]
        need = max(CTX) + 2048
        rep = POOL.repeat(need // len(POOL) + 2)
        self.ids = torch.stack([rep[o:o + need] for o in off])          # CPU
        self.x = None

    @property
    def n(self):
        return self.cache.get_seq_length()

    def chunk(self, e):
        s = self.n
        self.x = P.forward(model, self.ids[:, s:e].cuda(), self.cache).argmax(-1)[:, None]

    def prefill(self, N):
        """-> (peak over the prefill so far in this segment, trace of the last chunk)."""
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0, n0 = time.time(), self.n
        while self.n < N - 1024:
            self.chunk(min((self.n // 1024 + 1) * 1024, N))
        torch.cuda.synchronize()
        pk, res, sec, ntok = MM(), torch.cuda.max_memory_reserved(), time.time() - t0, self.n - n0
        inv = inventory(self.cache, self.x)
        t = trace(lambda: self.chunk(N))
        pk = max(pk, t["measured_peak"])
        return dict(peak=pk, inv_before_last_chunk=inv, unexplained_peak=attribution(t, inv), reserved=res, sec=sec, tok_s=self.B * ntok / max(sec, 1e-9), trace=t)

    def step(self):
        self.x = P.forward(model, self.x, self.cache).argmax(-1)[:, None]

    def decode(self, skip=8):
        """skip untimed steps (they bring PACE to its first boundary), timed steps, 1 traced step."""
        for _ in range(skip):
            self.step()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); m = a.steps - skip - 1
        for _ in range(m):
            self.step()
        torch.cuda.synchronize()
        sec, pk = time.time() - t0, MM()
        t = trace(self.step)
        inv = inventory(self.cache, self.x)
        return dict(peak=max(pk, t["measured_peak"]), tok_s=self.B * m / sec, ms_step=1000 * sec / m, trace=t, inv=inv,
                    unexplained_rest=inv["unexplained"] / inv["allocated"], unexplained_peak=attribution(t, inv))


def emit(f, **r):
    f.write(json.dumps(r) + "\n"); f.flush()
    g = 2 ** 30
    print({k: v for k, v in r.items() if k in ("kv", "batch", "ctx", "state", "phase", "oom")},
          {k: round(r[k] / g, 3) for k in ("peak", "reserved", "before", "after") if k in r},
          {k: round(r[k], 4) for k in ("tok_s", "ms_step", "unexplained_rest", "unexplained_peak", "sec") if k in r}, flush=True)


def at_ctx(f, ps, N, key):
    """Decode under each state at context N (cache holds N tokens, fp32 state), then one PACE prefill chunk."""
    emit(f, **key, state="fp32", phase="decode", **ps.decode())
    torch.cuda.reset_peak_memory_stats(); b0 = MA(); ps.cache.set_state("s8ef"); torch.cuda.synchronize()
    emit(f, **key, state="s8ef", phase="snapshot", before=b0, peak=MM(), after=MA())
    emit(f, **key, state="s8ef", phase="decode", **ps.decode())
    ps.cache.set_state("fp32")
    with P.pace_packed(model, pace, ps.cache):
        ps.cache.set_state("pace48")
        SP.set_positions(model, [ps.n] * ps.B)
        emit(f, **key, state="pace48", phase="decode", **ps.decode())
        torch.cuda.reset_peak_memory_stats()
        t = trace(lambda: ps.chunk(N + 1024))
        emit(f, **key, state="pace48", phase="prefill", n_tok_chunk=1024 - 3 * a.steps, peak=t["measured_peak"], trace=t)
    ps.cache.set_state("fp32")


for B in (int(x) for x in a.batch.split(",")):
    f = open(os.path.join(a.out, f"mem_{a.kv}_b{B}{'_wdense' if a.wdense else ''}.jsonl"), "w")
    key = dict(kv=a.kv, batch=B, wdense=a.wdense)
    try:
        if a.kv == "prog":
            for N in CTX:
                ps = Pass("prog", B); k = dict(key, ctx=N)
                emit(f, **k, state="fp32", phase="prefill_kv4_half", **ps.prefill(N // 2))
                with P.pace_packed(model, pace, ps.cache):         # the same point under PACE's prefill (one more KV4 chunk)
                    ps.cache.set_state("pace48"); SP.set_positions(model, [ps.n] * B)
                    torch.cuda.reset_peak_memory_stats()
                    t = trace(lambda: ps.chunk(N // 2 + 1024))
                    emit(f, **k, state="pace48", phase="prefill_kv4_half", peak=t["measured_peak"], trace=t)
                ps.cache.set_state("fp32")
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b0, t0 = MA(), time.time()
                ps.cache.requant(2); torch.cuda.synchronize()
                emit(f, **k, state="fp32", phase="shrink", before=b0, peak=MM(), after=MA(), sec=time.time() - t0)
                emit(f, **k, state="fp32", phase="prefill", **ps.prefill(N))
                at_ctx(f, ps, N, k)
                del ps
        else:
            ps = Pass(a.kv, B)
            for N in CTX:
                k = dict(key, ctx=N)
                emit(f, **k, state="fp32", phase="prefill", **ps.prefill(N))
                at_ctx(f, ps, N, k)
            if a.kv == "16":                                   # E-0068 / KIVI protocol: prompt in BF16, then stored at KV4
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b0, t0 = MA(), time.time()
                ps.cache.requant(4); torch.cuda.synchronize()
                emit(f, **dict(key, ctx=CTX[-1]), state="fp32", phase="snapshot_kv16_to_kv4", before=b0, peak=MM(), after=MA(), sec=time.time() - t0)
            del ps
        emit(f, **key, phase="complete")
    except torch.cuda.OutOfMemoryError as e:
        emit(f, **key, phase="oom", oom=str(e)[:300], tb=traceback.format_exc()[-600:])
        ps = None
    P.CUR["cache"] = None
    torch.cuda.empty_cache()
