"""E-0070 memory / speed probe at production batch sizes (launch_1 issue 1). Uses run70's own code (load, prefill,
splice, run_stream) on real panel documents and rebuilds the largest set of caches one run70 batch holds at once:
  base (prefill, P rows) + fp snapshot (P+T_r rows) + pert / w snapshot (P+T_r rows) + the live stream cache
  (spliced, grown to P+S rows, as at the end of the pert / kvswap / recip / wpert streams),
then decodes the last `--steps` steps of the horizon (attention over the full P+S rows). The snapshots and the live
cache are padded to their real lengths by repeating rows (memory and attention cost depend only on the shape), so no
NLL from this probe is a result. Also times `--steps` decode steps on a fresh P-row cache (start of the fp stream).
Records per batch size: torch max allocated / reserved, the process's nvidia-smi memory (incl. CUDA context),
ms per decode step (early / late), prefill seconds.
usage: python code/mem_probe.py --model 4b --batches 16,32,48 --out results/memprobe/4b.json
"""
import argparse
import copy
import json
import os
import subprocess
import time

import torch

import run70 as R


def smi_mem_mib():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    for ln in q.splitlines():
        p, m = [x.strip() for x in ln.split(",")]
        if int(p) == os.getpid():
            return int(m)
    return None          # pid namespace of the container may hide it; then the whole-GPU reading is used


def smi_gpu_mib():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                        "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout
    return int(q.strip().splitlines()[0])


def grow(cache, rows):
    """pad every attention layer's K / V to `rows` positions by repeating its last rows."""
    for l in R.attn_layers(cache):
        L = cache.layers[l]
        n = rows - L.keys.shape[2]
        if n > 0:
            L.keys = torch.cat([L.keys, L.keys[:, :, -1:].expand(-1, -1, n, -1)], 2).contiguous()
            L.values = torch.cat([L.values, L.values[:, :, -1:].expand(-1, -1, n, -1)], 2).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--docs", default="results/panel_ids.pt")
    ap.add_argument("--batches", required=True)
    ap.add_argument("--D", type=int, default=5376)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    d = torch.load(a.docs)
    P, TR = R.P, R.TR
    S = TR + a.D
    model = R.load(a.model)
    torch.cuda.synchronize()
    res = dict(model=a.model, S=S, P=P, gpu=torch.cuda.get_device_name(),
               weights_alloc_gb=torch.cuda.memory_allocated() / 2**30, smi_idle_gpu_mib=smi_gpu_mib(), runs=[])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for B in [int(x) for x in a.batches.split(",")]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            r = probe(model, d, B, S, a.steps)
        except torch.OutOfMemoryError as e:
            r = dict(B=B, oom=str(e)[:300])
        res["runs"].append(r)
        print(json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        if "oom" in r:
            break
        torch.cuda.empty_cache()
    print("DONE", flush=True)


def probe(model, d, B, S, steps):
    P, TR = R.P, R.TR
    if True:
        ids = d["ids"][:B, :P + S + 1].cuda()
        torch.cuda.synchronize(); t0 = time.time()
        base = model(input_ids=ids[:, :P], use_cache=True, logits_to_keep=1).past_key_values
        torch.cuda.synchronize(); t_pre = time.time() - t0
        peak_prefill = torch.cuda.max_memory_allocated() / 2**30
        # early decode timing (fresh P-row cache: start of the fp / pert streams)
        c = copy.deepcopy(base)
        torch.cuda.synchronize(); t0 = time.time()
        R.run_stream(model, c, ids, 0, S, stop=steps)
        torch.cuda.synchronize(); ms_early = (time.time() - t0) / steps * 1e3
        del c
        # the peak set: base + two T_r snapshots + live cache at P+S rows
        fp_snap = copy.deepcopy(base); grow(fp_snap, P + TR)
        x_snap = copy.deepcopy(fp_snap)
        live = R.splice(x_snap, fp_snap); grow(live, P + S - steps)
        torch.cuda.synchronize(); t0 = time.time()
        R.run_stream(model, live, ids, S - steps, S)
        torch.cuda.synchronize(); ms_late = (time.time() - t0) / steps * 1e3
        r = dict(B=B, prefill_sec=t_pre, peak_prefill_alloc_gb=peak_prefill,
                 peak_alloc_gb=torch.cuda.max_memory_allocated() / 2**30,
                 peak_reserved_gb=torch.cuda.max_memory_reserved() / 2**30,
                 smi_proc_mib=smi_mem_mib(), smi_gpu_mib=smi_gpu_mib(),
                 ms_per_step_early=ms_early, ms_per_step_late=ms_late)
        return r


if __name__ == "__main__":
    main()
