"""E-0111 exec_5: split PK's remaining seed-0/1 MATH+Zebra items (none with any PK row yet) into 2 id files, balanced by prompt length + A0-like length proxy (K3S5 n_tokens).
Order = the running PK process's queue (prompt length desc, stable). The running process works that queue head-first; the shards take the TAIL half (alternating to balance)."""
import json, collections, sys
X = '/SSD/actquant_rloop/E-0111'
elig = set(json.load(open(f'{X}/items/eligible111.json')))
ref = {}; 
for s in ('pm', 'pz'):
    for l in open(f'{X}/prod2/K3S5_{s}.jsonl'):
        r = json.loads(l); ref[(r['id'], r['k'])] = (r['n_in'], r['n_tokens'])
done = set()
for s in ('pm', 'pz'):
    for l in open(f'{X}/prod2/PK_{s}.jsonl'):
        r = json.loads(l); done.add(r['id'])
jobs = sorted([(k, v) for k, v in ref.items() if k[0] in elig], key=lambda kv: -kv[1][0])  # queue order (stable on id-sorted ties approx)
rem = [(k, v) for k, v in jobs if k[0] not in done]
ids = list(dict.fromkeys(k[0] for k, _ in rem))
tot = sum(v[1] for k, v in rem)
# tail half of the queue by expected tokens -> shards; head stays with the running process
acc = 0; tail = []
for k, v in reversed(rem):
    acc += v[1]
    tail.append(k[0])
    if acc >= 2 * tot / 3: break
tail = list(dict.fromkeys(tail))
w = [0, 0]; sh = [[], []]
cost = collections.defaultdict(int)
for k, v in rem: cost[k[0]] += v[1]
for i in sorted(tail, key=lambda i: -cost[i]):
    j = 0 if w[0] <= w[1] else 1; sh[j].append(i); w[j] += cost[i]
for j in (0, 1): json.dump(sorted(sh[j]), open(f'{X}/items/pk_rem_s{j}.json', 'w'))
print(dict(remaining_ids=len(ids), tail_ids=len(tail), shard_sizes=[len(s) for s in sh], shard_tok=w, head_tok=tot - sum(w), total_tok=tot))
