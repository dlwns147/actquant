"""rows_*.jsonl -> per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md.  --raw --dest --n (expected items/cell)
Score = mean per item. Paired differences: 10,000-draw item bootstrap, percentile 95%. n for a paired half-width of 4 points
= ceil((1.96 sd_diff / 0.04)^2), sd from these items (0 discordant items -> '0 disc'). Registered label on the whole-prompt rows:
USABLE = KV16 in [.20, .92], cap rate < 10% (pooled over the three arms), KV16 - KV2 lower 95% > 0; SATURATED = KV16 > .92;
FLOOR = KV16 < .20; INSENSITIVE = in range but lower <= 0; in range and sensitive but capped = CAPPED (no registered label)."""
import argparse, collections, glob, json, math, os
import numpy as np


def boot(d):
    d = np.asarray(d, float); m = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def need(d):
    s = float(np.std(d, ddof=1)) if len(d) > 1 else 0.
    return math.ceil((1.96 * s / .04) ** 2) if s > 0 else 0


def cell(R):
    D = collections.defaultdict(dict)
    for r in R: D[f"{r['arm']}{'s' if r['prefill'] == 'stream' else ''}"][r["id"]] = r
    ids = sorted(set.intersection(*[set(D[a]) for a in ("KV16", "KV4", "KV2")])); v = lambda a, I=ids: np.array([D[a][i]["score"] for i in I])  # noqa: E731
    o = dict(n=len(ids), score={a: float(np.mean([r["score"] for r in x.values()])) for a, x in D.items()}, cap={a: float(np.mean([r["cap"] for r in x.values()])) for a, x in D.items()},
             n_gen={a: float(np.mean([r["n_gen"] for r in x.values()])) for a, x in D.items()}, margin={a: float(np.mean([r["margin"] for r in x.values()])) for a, x in D.items()},
             mean_lp={a: float(np.mean([r["mean_lp"] for r in x.values()])) for a, x in D.items()}, diff={}, need={})
    P = [("KV16", "KV4"), ("KV4", "KV2"), ("KV16", "KV2")] + ([("KV4s", "KV2s"), ("KV16", "KV4s"), ("KV16", "KV2s"), ("KV4", "KV4s"), ("KV2", "KV2s")] if "KV4s" in D else [])
    for x, y in P:
        I = [i for i in ids if i in D[x] and i in D[y]]
        if not I: continue
        d = v(x, I) - v(y, I); o["diff"][f"{x}-{y}"] = boot(d) + (int((d > 0).sum()), int((d < 0).sum())); o["need"][f"{x}-{y}"] = need(d)
    o["text_same"] = {a: float(np.mean([D["KV16"][i]["text"] == D[a][i]["text"] for i in ids])) for a in ("KV4", "KV2")}
    o["top1_same"] = {a: float(np.mean([D["KV16"][i]["top5_ids"][0] == D[a][i]["top5_ids"][0] for i in ids])) for a in ("KV4", "KV2")}
    o["sec_item"] = float(np.mean([D["KV16"][i]["sec_prefill"] + D["KV16"][i]["sec_decode"] for i in ids])); o["peak_gib"] = max(r["peak_gib"] for r in R); o["ctx"] = float(np.mean([r["n_ctx"] for r in R]))
    k, cr, lo = o["score"]["KV16"], float(np.mean([o["cap"][a] for a in ("KV16", "KV4", "KV2")])), o["diff"]["KV16-KV2"][1]; o["cap_pooled"] = cr
    o["label"] = "SATURATED" if k > .92 else "FLOOR" if k < .20 else "INSENSITIVE" if lo <= 0 else "CAPPED" if cr >= .10 else "USABLE"
    return o, D, ids


def failure(r):
    if r["cap"]: return "cap"
    s = r["score"]
    if s == 1: return "correct"
    if not r["text"].strip(): return "empty"
    if r["task"] in ("mk3", "json_kv"): return "near-miss value (>= 80% chars)" if __import__("difflib").SequenceMatcher(None, r["gold"][0], r["text"].strip().strip("*: \n")).ratio() >= .8 else "wrong value"
    return "partial" if s > 0 else "wrong"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--dest", required=True); ap.add_argument("--n", type=int, required=True); a = ap.parse_args()
    M, T, X, pu, short = {}, [], ["# Examples"], [], []; out = open(f"{a.dest}/outputs.jsonl", "w")
    f2 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] ({t[3]}/{t[4]})"  # noqa: E731
    T += ["| cell | n | ctx | KV16 | KV4 | KV2 | KV16-KV4 (win/loss items) | KV4-KV2 | KV16-KV2 | cap 16/4/2 | gen tok 16/4/2 | text = KV16: 4 / 2 | first-token margin 16/4/2 | n for +-4pt: 16-4 / 4-2 | s/item | label |", "|" + "---|" * 16]
    S = ["| cell | KV4 stream | KV2 stream | KV4s-KV2s | KV16-KV4s | KV16-KV2s | KV4 whole-stream | KV2 whole-stream |", "|" + "---|" * 8]
    F = ["| cell | arm | failure types |", "|---|---|---|"]
    for p in sorted(glob.glob(f"{a.raw}/rows_*.jsonl"), key=lambda p: (not p.endswith("_32k.jsonl"), p)):
        nm = os.path.basename(p)[5:-6]; R = [json.loads(l) for l in open(p)]; o, D, ids = cell(R); M[nm] = o
        if o["n"] < a.n or any(len(x) < a.n for x in D.values()): short.append(f"{nm}:{ {k: len(x) for k, x in D.items()} }")
        g = lambda k, f: "/".join(format(o[k][x], f) for x in ("KV16", "KV4", "KV2"))  # noqa: E731
        T.append(f"| {nm} | {o['n']} | {o['ctx']:.0f} | " + " | ".join(f"{o['score'][x]:.3f}" for x in ("KV16", "KV4", "KV2")) + f" | {f2(o['diff']['KV16-KV4'])} | {f2(o['diff']['KV4-KV2'])} | {f2(o['diff']['KV16-KV2'])} | {g('cap', '.2f')} | {g('n_gen', '.0f')} | {o['text_same']['KV4']:.2f} / {o['text_same']['KV2']:.2f} | {g('margin', '.1f')} | {o['need']['KV16-KV4'] or '0 disc'} / {o['need']['KV4-KV2'] or '0 disc'} | {o['sec_item']:.0f} | {o['label']} |")
        if "KV4s-KV2s" in o["diff"]: S.append(f"| {nm} | {o['score']['KV4s']:.3f} | {o['score']['KV2s']:.3f} | " + " | ".join(f2(o["diff"][k]) for k in ("KV4s-KV2s", "KV16-KV4s", "KV16-KV2s", "KV4-KV4s", "KV2-KV2s")) + " |")
        for arm in D: F.append(f"| {nm} | {arm} | {dict(collections.Counter(failure(r) for r in D[arm].values()))} |")
        X.append(f"\n## {nm}")
        cand = [i for i in ids if len({round(D[x][i]['score'], 2) for x in D}) > 1][:2] + [i for i in ids if len({round(D[x][i]['score'], 2) for x in D}) == 1][:1]
        for i in cand[:3]:
            X.append(f"- `{i}` gold {json.dumps(D['KV16'][i]['gold'], ensure_ascii=False)[:160]}")
            X += [f"  - {x}: score {D[x][i]['score']:.2f}, first-token margin {D[x][i]['margin']:.2f}, mean lp {D[x][i]['mean_lp']:.2f}, {D[x][i]['n_gen']} tok: {json.dumps(D[x][i]['text'], ensure_ascii=False)[:200]}" for x in D]
        for r in R:
            out.write(json.dumps(r) + "\n"); arm = r["arm"] + ("_stream" if r["prefill"] == "stream" else "")
            for m, val in (("score", r["score"]), ("cap", r["cap"]), ("n_gen", r["n_gen"]), ("margin", r["margin"])):
                pu.append(dict(metric=m, group=arm, unit=f"{nm}|{r['id']}", value=val, by=dict(task=r["task"], length=str(r["L"] // 1024) + "k", prefill=r["prefill"])))
    open(f"{a.dest}/per_unit.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in pu)); json.dump(M, open(f"{a.dest}/metrics.json", "w"), indent=1)
    open(f"{a.dest}/tables.md", "w").write("## Main (whole prompt then quantize)\n" + "\n".join(T) + "\n\n## Prefill variants (s = 1,024-token chunks quantized as written; whole - stream)\n" + "\n".join(S) + "\n\n## Failure types\n" + "\n".join(F) + "\n")
    open(f"{a.dest}/examples.md", "w").write("\n".join(X) + "\n"); print("cells", len(M), "short", short); raise SystemExit(1 if short else 0)


if __name__ == "__main__": main()
