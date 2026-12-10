"""Item 1 (CPU): widths GGA@44 gives each GDN layer's heads, layer 0 against the rest."""
import json, os, torch
P = torch.load(os.environ["E67"] + "/results/gga_plan.pt", map_location="cpu")["plan"]
CODE = {2: 4096 + 256 + 1024, 4: 8192 + 512, 6: 12288 + 512, 8: 16384 + 512, 16: 32768}   # bytes per head
rows = []
for k in sorted(P):
    b = P[k][0]
    rows.append(dict(gdn=k, model_layer=k + k // 3, mean=float(b.float().mean()), min=int(b.min()),
                     n={w: int((b == w).sum()) for w in CODE}, share8=float((b == 8).float().mean()),
                     share16=float((b == 16).float().mean()), mean_int=float(b[b != 16].float().mean()),
                     bytes=sum(CODE[int(x)] for x in b)))
tot = sum(r["bytes"] for r in rows)
assert tot == 7465984, tot
rest = torch.cat([P[k][0] for k in P if k])
json.dump(dict(layers=rows, total_bytes=tot, rest=dict(mean=float(rest.float().mean()),
          share8=float((rest == 8).float().mean()), share16=float((rest == 16).float().mean()))),
          open("results/item1.json", "w"), indent=1)
with open("results/item1.md", "w") as f:
    f.write("| GDN | layer | mean b | mean b (non-pivot) | min | 2 | 4 | 6 | 8 | 16 | bytes share |\n|" + "---|" * 11 + "\n")
    for r in rows:
        f.write(f"| {r['gdn']} | {r['model_layer']} | {r['mean']:.2f} | {r['mean_int']:.2f} | {r['min']} | "
                + " | ".join(str(v) for v in r["n"].values()) + f" | {r['bytes'] / tot:.3f} |\n")
print(open("results/item1.md").read()); print(json.load(open("results/item1.json"))["rest"])
