"""raw_{A,B}.npz -> results/metrics.json, results/tables.md, results/per_unit.jsonl, results/outputs.jsonl. Trace-level bootstrap (seed 79079, 10000)."""
import json, os, numpy as np, torch
from transformers import AutoTokenizer
d = torch.load("results/traces.pt"); meta = d["meta"]; ids = d["ids"].numpy(); W = 512; H = 7680
Z = {s: dict(np.load(f"results/raw_{s}.npz")) for s in "AB"}; P = json.load(open("results/picks.json")); ATT = P["layers"]
sp = np.array([m["split"] for m in meta]); col = lambda n: np.array([m[n] for m in meta])
rng = np.random.default_rng(79079)
def tok(s, a, w, k="nll"): return Z[s][f"{a}|{k}.{w}"].astype(float)
def ex(a, w, s="AB"): return np.concatenate([(tok(x, a, w) - tok(x, "fp", w)).mean(1) for x in s])
def bi(n): return rng.integers(0, n, (10000, n))
def ci(x): b = x[bi(len(x))].mean(1); return dict(mean=float(x.mean()), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)), n=len(x), sd=float(x.std(ddof=1)), n_pos=int((x > 0).sum()))
def ratio(n, f, shift=None):
    if shift is not None: n = n + (shift - n.mean() / f.mean()) * f
    j = bi(len(n)); q = n[j].mean(1) / f[j].mean(1)
    return dict(est=float(n.mean() / f.mean()), lo=float(np.quantile(q, .025)), hi=float(np.quantile(q, .975)), n=len(n), denom_boot_min=float(f[j].mean(1).min()))
f4 = lambda c: f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"
fr = lambda c: f"{c['est']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]"
R = {}; T = ["# E-0079 tables (excess NLL over full-precision KV, nats / token; 512 tokens per window; 95% trace bootstrap)", "", "## Arms, all traces", "", "| arm | window | A+B | A | B | traces > 0 | p(top-1 differs from FP) | FP NLL |", "|-|-|-|-|-|-|-|-|"]
arms = [a for a in ["kv2", "kv3", "kv4", "readall2", "readall3", "readall4", "H_kv2rows4_kv2state", "H_kv2rows4_fpstate", "H_cleanstate_rows4_fpstate", "cleanstate_kv2", "fprows4_kv2state", "fprows4_fpstate", "fprows2_fpstate"]]
for a in arms:
    for w in (2048, H):
        if f"{a}|nll.{w}" not in Z["A"]: continue
        c = {s: ci(ex(a, w, s)) for s in ("AB", "A", "B")}; R[f"{a}.{w}"] = c
        fl = np.mean([np.mean(tok(s, a, w, "am") != tok(s, "fp", w, "am")) for s in "AB"])
        T.append(f"| {a} | {w} | {f4(c['AB'])} | {f4(c['A'])} | {f4(c['B'])} | {c['AB']['n_pos']}/{c['AB']['n']} | {fl:.3f} | {np.mean([tok(s,'fp',w).mean() for s in 'AB']):.3f} |")
T += ["", "## KV2 excess by factor", "", "| window | group | n | excess |", "|-|-|-|-|"]
for w, r in ((2048, "rep2k"), (H, "rep8k")):
    x = ex("kv2", w)
    for nm, g in (("source E-0067", col("src") == "E-0067"), ("source E-0066", col("src") == "E-0066"), ("correct", col("correct") == True), ("not correct", col("correct") == False), ("repeated 16-grams >= 5%", col(r) >= .05), ("repeated < 5%", col(r) < .05)):
        T.append(f"| {w} | {nm} | {g.sum()} | {f4(ci(x[g]))} |")
    m = np.concatenate([tok(s, "fp", w, "mar") for s in "AB"]); e = np.concatenate([tok(s, "kv2", w) - tok(s, "fp", w) for s in "AB"])
    for nm, g in (("token: FP margin < 1", m < 1), ("token: 1-4", (m >= 1) & (m < 4)), ("token: >= 4", m >= 4)):
        T.append(f"| {w} | {nm} | {g.mean():.2f} of tokens | {e[g].mean():+.4f} per token; share of excess {e[g].sum()/e.sum():.2f} |")
T += ["", "## Per-layer scores, split A", "", "| layer | b | incremental 8K | read-only 8K | inc - read 8K | incremental 2K | read-only 2K |", "|-|-|-|-|-|-|-|"]
for l in ATT:
    for b in (2, 3):
        c = {(k, w): ci(ex(f"{k}.{l}.{b}", w, "A")) for k in ("inc", "read") for w in (H, 2048)}; R[f"layer.{l}.{b}"] = {f"{k}.{w}": v for (k, w), v in c.items()}
        dd = ci(ex(f"inc.{l}.{b}", H, "A") - ex(f"read.{l}.{b}", H, "A")); R[f"layer.{l}.{b}"]["inc-read"] = dd
        T.append(f"| {l} | {b} | {f4(c['inc',H])} | {f4(c['read',H])} | {f4(dd)} | {f4(c['inc',2048])} | {f4(c['read',2048])} |")
T += ["", "Summed single-layer scores vs all layers at once (A, 8K): " + "; ".join(f"{k} b{b}: sum {sum(ex(f'{k}.{l}.{b}', H, 'A').mean() for l in ATT):+.4f} vs {ex(full+str(b), H, 'A').mean():+.4f}" for k, full in (("inc", "kv"), ("read", "readall")) for b in (2, 3))]
T += ["", "## Picks and split B", "", f"layers {ATT}; incremental pick {P['picks']['inc']}; read-only pick {P['picks']['read']}; KV3 = {[3]*8}", "", "| arm / contrast | 2K | 8K |", "|-|-|-|"]
for a in ("pick_inc", "pick_read", "kv3"):
    T.append(f"| {a} | " + " | ".join(f4(ci(ex(a, w, "B"))) for w in (2048, H)) + " |")
for x, y in (("pick_inc", "pick_read"), ("pick_inc", "kv3"), ("pick_read", "kv3")):
    c = {w: ci(ex(x, w, "B") - ex(y, w, "B")) for w in (2048, H)}; R[f"{x}-{y}"] = {str(w): v for w, v in c.items()}
    T.append(f"| {x} - {y} | {f4(c[2048])} | {f4(c[H])} |")
full = ex("kv2", H); n1 = ex("H_kv2rows4_kv2state", H); n2 = ex("H_cleanstate_rows4_fpstate", H)
T += ["", "## Item 4, 8K: shares of the full KV2 excess", "", "| numerator | A+B | A | B |", "|-|-|-|-|"]
for a in ("H_kv2rows4_kv2state", "H_kv2rows4_fpstate", "H_cleanstate_rows4_fpstate", "cleanstate_kv2", "fprows4_kv2state", "fprows4_fpstate", "fprows2_fpstate", "readall2", "kv4"):
    c = {s: ratio(ex(a, H, s), ex("kv2", H, s)) for s in ("AB", "A", "B")}; R[f"share.{a}"] = c
    T.append(f"| {a} | " + " | ".join(fr(c[s]) for s in ("AB", "A", "B")) + " |")
rem = n1 - n2; R["removal"] = ratio(rem, n1); R["proj_H"] = {str(h): ratio(n1, full, h) for h in (.30, .15)}; R["proj_removal"] = {str(h): ratio(rem, n1, h) for h in (.5, .25)}
# a pathological denominator (bootstrap mean <= 0) makes the percentile interval meaningless: counted as not separated
sep = lambda q, a, b: bool(q[b]["hi"] < q[a]["lo"] and q[b]["denom_boot_min"] > 0)
T += ["", f"removal = 1 - clean-state / plain inherited excess: {fr(R['removal'])} (smallest bootstrap denominator {R['removal']['denom_boot_min']:+.4f})",
      "projected H: " + "; ".join(f"{k} -> {fr(v)}" for k, v in R["proj_H"].items()) + " | projected removal: " + "; ".join(f"{k} -> {fr(v)}" for k, v in R["proj_removal"].items())]
D = {"1 full KV2 excess at 8K >= .020": bool(full.mean() >= .020), "2a picks differ": P["picks"]["inc"]["bits"] != P["picks"]["read"]["bits"],
     "2b incremental pick lower, 95% interval < 0 (B, 8K)": bool(R["pick_inc-pick_read"][str(H)]["hi"] < 0), "3a separates H .30 / .15": sep(R["proj_H"], "0.3", "0.15"), "3b separates removal 1/2 / 1/4": sep(R["proj_removal"], "0.5", "0.25")}
R["decision"] = D; R["continue"] = all(D.values())
T += ["", "## Decision rule", ""] + [f"- {k}: {'holds' if v else 'FAILS'}" for k, v in D.items()] + [f"- all hold: {R['continue']}"]
u = json.load(open("results/smoke/unit.json")).get("block_vs_step", {}).get("kv2", {})
if u:
    T += ["", "## Numerical noise of KV2 (same 2 traces, per-trace mean NLL)", ""] + [f"- {w}: step, batch 16 {tok('A','kv2',int(w))[:2].mean(1).round(4).tolist()}; step, batch 2 {np.round(u[w]['step'],4).tolist()}; block 32, batch 2 {np.round(u[w]['block'],4).tolist()}" for w in ("2048", "7680")]
T += ["", "## Per trace, KV2 and item 4 (8K)", "", "| idx | split | source | correct | rep 8K | FP NLL 8K | KV2 2K | KV2 8K | KV2 rows@4b, KV2 state | KV2 rows@4b, clean state while written | clean rows@2b | KV4 |", "|" + "-|" * 12]
cols = [ex("kv2", 2048), full, n1, n2, ex("fprows2_fpstate", H), ex("kv4", H)]; fpn = np.concatenate([tok(s, "fp", H).mean(1) for s in "AB"])
for i, m in enumerate(meta):
    T.append(f"| {m['idx']} | {m['split']} | {m['src']} | {m['correct']} | {m['rep8k']:.2f} | {fpn[i]:.3f} | " + " | ".join(f"{c[i]:+.4f}" for c in cols) + " |")
tk = AutoTokenizer.from_pretrained(os.environ["M4B"]); T += ["", "## Examples (full KV2, 8K: largest loss and largest gain tokens)", ""]
e = np.concatenate([tok(s, "kv2", H) - tok(s, "fp", H) for s in "AB"]); F = {k: np.concatenate([Z[s][k] for s in "AB"]) for k in ("fp|am.7680", "kv2|am.7680", "fp|mar.7680", "kv2|mar.7680")}
for nm, o in (("loss", np.argsort(-e.ravel())[:3]), ("gain", np.argsort(e.ravel())[:3])):
    for q in o:
        i, t = divmod(int(q), W); p = H + t
        T.append(f"- {nm} {e[i,t]:+.2f} nats, item {meta[i]['idx']} pos {p}: context {tk.decode(ids[i,p-24:p+1])!r} -> target {tk.decode(ids[i,p+1:p+2])!r}; FP top-1 {tk.decode([int(F['fp|am.7680'][i,t])])!r} (margin {F['fp|mar.7680'][i,t]:.2f}), KV2 top-1 {tk.decode([int(F['kv2|am.7680'][i,t])])!r} ({F['kv2|mar.7680'][i,t]:.2f})")
json.dump(R, open("results/metrics.json", "w"), indent=1); open("results/tables.md", "w").write("\n".join(T) + "\n")
with open("results/per_unit.jsonl", "w") as fu, open("results/outputs.jsonl", "w") as fo:
    for s in "AB":
        idx = Z[s]["idx"]
        for key in Z[s]:
            if "|nll." not in key: continue
            a, w = key.split("|nll."); v = Z[s][key].mean(1)
            for j, i in enumerate(idx):
                by = dict(history="2K" if w == "2048" else "8K", split=s)
                fu.write(json.dumps(dict(metric="nll", group=a, unit=f"{int(i)}:{by['history']}", value=float(v[j]), split=s, by=by)) + "\n")
                fo.write(json.dumps(dict(idx=int(i), arm=a, history=by["history"], split=s, n_tokens=W, nll=float(v[j]), margin_mean=float(Z[s][f"{a}|mar.{w}"][j].mean()), top1_eq_fp=float(np.mean(Z[s][f"{a}|am.{w}"][j] == Z[s][f"fp|am.{w}"][j])), arrays=f"results/raw_{s}.npz")) + "\n")
open("results/finalize.done", "w").write("E-0079-A E-0079-B2\n"); print("\n".join(T[-40:]))
