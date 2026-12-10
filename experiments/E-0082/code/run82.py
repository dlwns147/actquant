"""E-0082 runner (GPU). Reuses E-0070's load / splice / Rec and E-0067's GGACodec.
item2: per GDN layer l: pert = the layer's state through GGA@44's codec at the prompt end and after every decode step
  < 1024, released to fp's state before step 1024; kvswap = pert's snapshot with fp's KV rows of [P, P+1024).
item4: fp and the plans of results/plans.pt, all heads, prompt end + every decode step, 2048 steps.
Documents: E-0069's 64 units; alloc = even index within source, held = odd (fixed before any run). One batch = one split.
Per stream and step: NLL, top1-top2 margin, argmax. Resumable: one npz per (split, stream)."""
import argparse, copy, json, os, time
import numpy as np, torch
import run70 as R
from statecodecs import GGACodec
PLAN = os.environ["E67"] + "/results/gga_plan.pt"
S, P, TR = 2048, R.P, R.TR


def docs():
    d = torch.load(os.environ["E67"].replace("E-0067", "E-0069") + "/results/docs.pt")
    out, seen = {"alloc": [], "held": []}, {}
    for j, m in enumerate(d["meta"]):
        if m["split"] != "unit":
            continue
        n = seen.get(m["source"], 0); seen[m["source"]] = n + 1
        out["alloc" if n % 2 == 0 else "held"].append(j)
    return d, out


def decode(model, cache, ids, start, end, quant=None, qlayers=(), order=None, release=None, snap=False):
    rec, sn = R.Rec(ids.shape[0], S, ids.device), None

    def q():
        for g in qlayers:
            st = cache.layers[order[g]].recurrent_states[0]
            st.copy_(quant.quantize(st, g))
    if quant is not None and start == 0:
        q()                                                      # prompt-end rounding
    for i in range(start, end):
        if i == TR and start < TR:
            if release is not None:
                for g in qlayers:
                    cache.layers[order[g]].recurrent_states[0].copy_(release.layers[order[g]].recurrent_states[0])
            if snap:
                sn = copy.deepcopy(cache)
        lg = model(input_ids=ids[:, P + i:P + i + 1], past_key_values=cache, use_cache=True).logits[:, -1]
        rec.add(i, lg, ids[:, P + i + 1])
        if quant is not None and (release is None or i < TR):
            q()
    return rec, sn


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["item2", "item4", "smoke"], required=True)
    ap.add_argument("--layers", default="all"); ap.add_argument("--splits", default="alloc,held")
    ap.add_argument("--n", type=int, default=32); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, sp = docs()
    model = R.load("4b")
    order = sorted(R.gdn_modules(model))                         # GDN ordinal (plan key) -> model layer
    assert len(order) == 24
    info = {"splits": {k: [d["meta"][j]["doc"] for j in v] for k, v in sp.items()}, "order": order}
    json.dump(info, open(a.out + "/run.json", "w"), indent=1)
    for split in (["held"] if a.mode == "item4" else a.splits.split(",")):
        ids = d["ids"][sp[split][:a.n]].cuda()
        names = [d["meta"][j]["doc"] for j in sp[split][:a.n]]
        base = model(input_ids=ids[:, :P], use_cache=True, logits_to_keep=1).past_key_values

        def save(name, rec, t0):
            torch.cuda.synchronize()
            np.savez_compressed(f"{a.out}/{split}.{name}.npz", docs=np.array(names), **rec.np())
            print(f"{split} {name} {time.time() - t0:.1f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G "
                  f"nll {float(rec.nll.nanmean()):.4f}", flush=True)
        t0 = time.time()
        fp, fs = decode(model, copy.deepcopy(base), ids, 0, S, snap=True)
        save("fp", fp, t0)
        if a.mode == "item4":
            plans = torch.load("results/plans.pt", map_location="cpu")
            del fs
            for nm, bits in plans.items():
                if os.path.exists(f"{a.out}/{split}.{nm}.npz"): continue
                c = GGACodec(PLAN, measure_at=-1)
                c.plan = {g: (bits[g], c.plan[g][1]) for g in c.plan}
                t0 = time.time()
                r, _ = decode(model, copy.deepcopy(base), ids, 0, S, c, range(24), order)
                save(nm, r, t0)
            continue
        for g in (range(24) if a.layers == "all" else map(int, a.layers.split(","))):
            if os.path.exists(f"{a.out}/{split}.kvswap{g}.npz"): continue
            c = GGACodec(PLAN, measure_at=-1)
            t0 = time.time()
            r, ps = decode(model, copy.deepcopy(base), ids, 0, S, c, [g], order, release=fs, snap=True)
            save(f"pert{g}", r, t0); t0 = time.time()
            k, _ = decode(model, R.splice(ps, fs), ids, TR, S)
            save(f"kvswap{g}", k, t0)
            if a.mode == "smoke":                                # sanity: no-op splices reproduce NLL bit for bit
                for nm, sn, rr in (("noop_fp", fs, fp), ("noop_pert", ps, r)):
                    z, _ = decode(model, R.splice(sn, sn), ids, TR, TR + 64)
                    e = (z.nll[:, TR:TR + 64] - rr.nll[:, TR:TR + 64]).abs().max()
                    print(f"SANITY {nm} max |dNLL| expected 0 actual {float(e)}", flush=True)
                pre = (r.nll[:, :TR] - fp.nll[:, :TR]).mean(); post = (r.nll[:, TR:] - fp.nll[:, TR:]).mean()
                print(f"pert excess NLL before release {float(pre):.4f} after {float(post):.4f}", flush=True)
            del ps
        if a.mode == "smoke":                                    # sanity: this hook == StateQuant's own patch
            import statequant as sq
            n = 32; c = GGACodec(PLAN, measure_at=-1)
            m, _ = decode(model, copy.deepcopy(base), ids, 0, n, c, range(24), order)
            c2 = GGACodec(PLAN, measure_at=-1)
            with sq.apply(model, c2):
                ca = model(input_ids=ids[:, :P], use_cache=True, logits_to_keep=1).past_key_values
                y, _ = decode(model, ca, ids, 0, n)
            print(f"SANITY hook vs StateQuant max |dNLL| over {n} steps: expected 0 actual "
                  f"{float((m.nll[:, :n] - y.nll[:, :n]).abs().max())}; vs fp {float((m.nll[:, :n] - fp.nll[:, :n]).abs().max())}")
    print("DONE")


if __name__ == "__main__":
    main()
