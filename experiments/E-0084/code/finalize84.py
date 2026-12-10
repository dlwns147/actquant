"""E-0084 finalize -> results/{per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md}. Facts only.
Arms: a2k3, a2mix (this experiment's raw/gsm) and the audited references a2 (KV4), a3 (KV2) read from E-0068's raw/gsm.
Smoke mode (--smoke): all four arms from results/smoke/raw/gsm (2 train items each)."""
import argparse, json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from finalize84_lib import paired  # noqa

E68 = "/SSD/actquant_rloop/work/rloop/experiments/E-0068/results/raw/gsm"
ARMS = ["a2", "a3", "a2k3", "a2mix"]
RUNS = [("nothink", "greedy"), ("nothink", "sample"), ("think", "sample")]
NEW = ("a2k3", "a2mix")
# KV KiB/token from the e61.cell_bytes packing formula (KV part), per attention layer, at reference cache lengths S:
# per layer 2 x kv_heads x head_dim values per token; nq = ((S-32)//32)*32 tokens quantized (b-bit codes + 4/32 B fp16 scale+zero
# per value), the other S-nq tokens BF16 (2 B). Geometry read from the loaded model config (M4B); layer bits per arm below.
REF_LENS = (4096, 16384, 131072)
KV_G = KV_R = 32


def _geom():
    c = json.load(open(os.environ["M4B"] + "/config.json")); c = c.get("text_config", c)
    lt = c["layer_types"]
    return dict(kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"], att=[i for i, t in enumerate(lt) if t == "full_attention"])


def layer_bytes(bits, S, g):
    per_tok = 2 * g["kv_heads"] * g["head_dim"]
    nq = ((S - KV_R) // KV_G) * KV_G if S > KV_R else 0
    return per_tok * (nq * (bits / 8 + 4 / KV_G) + (S - nq) * 2)


def kv_kib(layer_bits, S, g):  # layer_bits {attention layer idx: bits} -> KiB/token at cache length S
    return sum(layer_bytes(b, S, g) for b in layer_bits.values()) / S / 1024


def arm_layer_bits(arm, g):
    att = g["att"]
    return {i: {"a2": 4, "a3": 2, "a2k3": 3}.get(arm) or (4 if i in (27, 31) else 2) for i in att}


KV_BITS = {"a2": 4, "a3": 2, "a2k3": 3, "a2mix": 2.5}
KV_KIB = {}  # filled in main: {arm: {S: KiB/token}}
PAIRS = [("a2k3", "a2"), ("a2k3", "a3"), ("a2mix", "a2"), ("a2mix", "a3"), ("a2k3", "a2mix")]


def lj(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--dest", required=True)
    ap.add_argument("--expect", type=int, default=300); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    g = _geom()
    for arm in ARMS:
        KV_KIB[arm] = {S: kv_kib(arm_layer_bits(arm, g), S, g) for S in REF_LENS}
    pu, outs, problems = [], [], []
    vals = defaultdict(lambda: defaultdict(dict)); tab = {}; rowsby = {}
    for arm in ARMS:
        for mode, dec in RUNS:
            d = a.raw if (a.smoke or arm in NEW) else E68
            fn = f"{d}/{arm}_{mode}_{dec}.jsonl"
            rows = {r["idx"]: r for r in lj(fn)}.values()
            rows = list(rows)
            if len(rows) != a.expect:
                problems.append(f"{arm}_{mode}_{dec}: {len(rows)} rows (expected {a.expect})")
            if not rows: continue
            rowsby[(arm, mode, dec)] = rows
            ep = f"{mode}_{dec}"
            for r in rows:
                by = {"endpoint": f"gsm_{ep}", "arm": arm}
                u = str(r["idx"])
                ms = {f"gsm_{ep}_correct": int(r["correct"])}
                if mode == "think":
                    ms.update(think_cap=int(r["hit_cap"]), think_loop=int(bool(r["loop"])), think_tokens=r["n_tokens"])
                else:
                    ms.update(nothink_cap=int(r["hit_cap"]), nothink_loop=int(bool(r["loop"])))
                for m, v in ms.items():
                    m2 = m if m.startswith("gsm") else f"{m}_{dec}" if mode == "nothink" else m
                    pu.append(dict(metric=m2, group=arm, unit=u, value=v, by=by)); vals[m2][arm][u] = v
                outs.append(dict(endpoint=f"gsm_{ep}", arm=arm, unit=u, gold=r["gold"], answer=r["answer"], correct=r["correct"],
                                 ftype=r["ftype"], n_tokens=r["n_tokens"], hit_cap=r["hit_cap"], loop=r["loop"],
                                 ent_mean=r["ent_mean"], top1_mean=r["top1_mean"], margin_median=r["margin_median"],
                                 low_margin_frac=r["low_margin_frac"], logp_tok_sum=r["logp_tok_sum"],
                                 ids_file=f"{fn}", traces_file=fn.replace(".jsonl", ".traces.npz")))
            n = len(rows)
            tab[(arm, mode, dec)] = dict(n=n, acc=sum(r["correct"] for r in rows) / n, cap=sum(r["hit_cap"] for r in rows) / n,
                loop=sum(bool(r["loop"]) for r in rows) / n, tok_mean=sum(r["n_tokens"] for r in rows) / n,
                margin_med=sorted(r["margin_median"] for r in rows)[n // 2], ent=sum(r["ent_mean"] for r in rows) / n,
                lowm=sum(r["low_margin_frac"] for r in rows) / n, ftypes=dict(Counter(r["ftype"] for r in rows)))
    with open(f"{a.dest}/per_unit.jsonl", "w") as f:
        for r in pu: f.write(json.dumps(r) + "\n")
    with open(f"{a.dest}/outputs.jsonl", "w") as f:
        for r in outs: f.write(json.dumps(r) + "\n")
    L = ["# E-0084 tables (finalize84.py; facts only)\n", "## Per arm and endpoint\n",
         "| arm | KV bits (mean) | KV KiB/token @4K / 16K / 128K | endpoint | n | acc | cap rate | loop rate | tokens mean | median top1-top2 margin | mean entropy | frac steps margin<0.5 | failure types |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (arm, mode, dec), t in tab.items():
        L.append(f"| {arm} | {KV_BITS[arm]} | {' / '.join(f'{KV_KIB[arm][S]:.3f}' for S in REF_LENS)} | {mode}_{dec} | {t['n']} | {t['acc']:.3f} | {t['cap']:.3f} | {t['loop']:.3f} | "
                 f"{t['tok_mean']:.0f} | {t['margin_med']:.2f} | {t['ent']:.3f} | {t['lowm']:.3f} | {t['ftypes']} |")
    metrics = {"problems": problems, "per_arm": {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in tab.items()}, "kv_kib_per_token": {k: {str(S): v for S, v in d.items()} for k, d in KV_KIB.items()}, "kv_ref_lens": list(REF_LENS), "kv_geometry": g, "paired": {}}
    L += ["\n## Paired differences (arm - reference), shared items, bootstrap 95% CI (2000, seed 0), exact sign-test p\n",
          "| metric | arm | ref | n | arm mean | ref mean | diff | CI95 | arm-only | ref-only | sign p |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in sorted(vals):
        for x, y in PAIRS:
            if x in vals[m] and y in vals[m]:
                p = paired(vals[m][x], vals[m][y]); metrics["paired"][f"{m}|{x}|{y}"] = p
                L.append(f"| {m} | {x} | {y} | {p['n']} | {p['arm']:.3f} | {p['ref']:.3f} | {p['diff']:+.3f} | [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | {p['arm_only']} | {p['ref_only']} | {p['sign_p']:.3g} |")
    # discordant breakdown: where the arm and the reference disagree on correctness (decoded failure types)
    L += ["\n## Failure-type counts of the discordant items (correct for one arm only), per endpoint\n"]
    for mode, dec in RUNS:
        for x, y in PAIRS:
            rx = {r["idx"]: r for r in rowsby.get((x, mode, dec), [])}; ry = {r["idx"]: r for r in rowsby.get((y, mode, dec), [])}
            c = Counter((rx[i]["ftype"], ry[i]["ftype"]) for i in rx if i in ry and rx[i]["correct"] != ry[i]["correct"])
            if c: L.append(f"- {mode}_{dec} {x} vs {y}: " + ", ".join(f"({k[0]} | {k[1]}): {v}" for k, v in sorted(c.items(), key=lambda z: -z[1])))
    open(f"{a.dest}/tables.md", "w").write("\n".join(L) + "\n")
    json.dump(metrics, open(f"{a.dest}/metrics.json", "w"), indent=1)
    # examples: per new arm and endpoint one item correct vs a2 wrong... and the opposite (win / loss vs a2)
    E = ["# Examples (decoded from stored ids; first 300 chars of the tail)\n"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
    for arm in NEW:
        for mode, dec in RUNS:
            rx = {r["idx"]: r for r in rowsby.get((arm, mode, dec), [])}; ry = {r["idx"]: r for r in rowsby.get(("a2", mode, dec), [])}
            win = [i for i in rx if i in ry and rx[i]["correct"] and not ry[i]["correct"]][:1]
            loss = [i for i in rx if i in ry and not rx[i]["correct"] and ry[i]["correct"]][:1]
            for tag, lst in (("win vs a2", win), ("loss vs a2", loss)):
                for i in lst:
                    r = rx[i]; txt = tok.decode(r["ids"][-120:], skip_special_tokens=False).replace("\n", " ")
                    E.append(f"- {arm} {mode}_{dec} item {i} ({tag}): gold {r['gold']} answer {r['answer']} ftype {r['ftype']} tokens {r['n_tokens']} "
                             f"entropy {r['ent_mean']:.3f} top1 {r['top1_mean']:.3f} median margin {r['margin_median']:.2f}; a2 ftype {ry[i]['ftype']}; tail: ...{txt[-300:]}")
    open(f"{a.dest}/examples.md", "w").write("\n".join(E) + "\n")
    print("problems:", problems)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
