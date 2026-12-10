import json,glob,collections
n=json.load(open("results/n_per_model.json"))
for f in sorted(glob.glob("results/raw/*/*/*.jsonl")):
    k=f.split("/")[2]; ids=[json.loads(l)["idx"] for l in open(f)]
    assert len(ids)==n[k]==len(set(ids)),f
print("all cells complete")
