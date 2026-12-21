"""E-0187 stage-2 FRESH-Zebra spec builder (CPU, in the container: tokenizer). Same row format, prompt builder, cap and seed rule as mkspecs187s2.py
(imported from it, unchanged); items from results/items_stage2_fresh.json (546 generated ZebraLogic puzzles, seed 187003, label fresh).
  mkspecs187s2f.py OUTDIR [--per-job 78]   -> OUTDIR/s2f_NN.json (rid s2fz<idx>, meta label fresh, task zebra) + OUTDIR/s2f_manifest.json
Rows are dealt round-robin (row k -> job k % n_jobs) so each job holds the same grid mix. Both arms (HX, Q9) get the identical row list per job. The 88 fresh MATH items are already in specs s2_* (label fresh) and are NOT repeated here."""
import json, os, sys, hashlib, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkspecs187s2 as S                                             # ids_of, row, CAP, SEED0, TOKP (frozen stage-2 builder)
ITEMS = '/SSD/actquant_rloop/E-0187/results/items_stage2_fresh.json'  # copy of rloop experiments/E-0187/results/items_stage2_fresh.json


def main(a, tok):
    I = json.load(open(ITEMS)); assert I['all_checks'] and I['fresh_zebra_n'] == 546
    rows = []; seen = set()
    for x in I['fresh_zebra']:
        rid = f"s2fz{int(x['idx'])}"; assert rid not in seen, rid; seen.add(rid)
        rows.append(S.row(rid, S.ids_of(tok, x), S.SEED0 + int(x['idx']), dict(item=x['id'], idx=int(x['idx']), task='zebra', gold=x['gold'], label='fresh',
                                                                          plan='HX1017', bin=None, level=x.get('level'), subject=x.get('subject'))))
    os.makedirs(a.outdir, exist_ok=True); man = []
    nj = -(-len(rows) // a.per_job)                                  # round-robin over the grid-sorted rows: every job gets the same grid mix (balanced wall time)
    for j in range(nj):
        part = rows[j::nj]; nm = f's2f_{j:02d}'; fn = f'{a.outdir}/{nm}.json'
        json.dump(dict(rows=part, plan='HX1017'), open(fn, 'w'))
        man.append(dict(job=nm, rows=len(part), math=0, zebra=len(part), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest(),
                        prompt_tokens=dict(min=min(len(r['prompt_ids']) for r in part), max=max(len(r['prompt_ids']) for r in part))))
    pl = sorted(len(r['prompt_ids']) for r in rows)
    json.dump(dict(items=ITEMS, items_sha256=hashlib.sha256(open(ITEMS, 'rb').read()).hexdigest(), sets=['fresh_zebra'], per_job=a.per_job, n_rows=len(rows),
                   n_math=0, n_zebra=len(rows), by_label=dict(fresh=len(rows)), cap=S.CAP, seed_rule='162001 + idx (idx 187000 + k)',
                   prompt_tokens=dict(mean=sum(pl) / len(pl), p10=pl[len(pl) // 10], p50=pl[len(pl) // 2], p90=pl[9 * len(pl) // 10], max=pl[-1]), jobs=man),
              open(f'{a.outdir}/s2f_manifest.json', 'w'), indent=1)
    print('s2f', len(rows), 'rows', len(man), 'jobs', [(m['job'], m['rows']) for m in man], 'prompt tokens p50', pl[len(pl) // 2])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('outdir'); p.add_argument('--per-job', type=int, default=78)
    a = p.parse_args()
    from transformers import AutoTokenizer
    main(a, AutoTokenizer.from_pretrained(S.TOKP))
