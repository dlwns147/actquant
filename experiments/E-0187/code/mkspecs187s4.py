"""E-0187 step 4 (closing-mechanism test): pair lists + forced-scoring specs (login node, CPU, stdlib + numpy; no tokenizer needed).

Sources (cluster copy of the stage-2 outputs, read-only):
  results/rows_{HX,Q9}_{math,zebra}.jsonl  (r32 scorer rows: id, task, seed, gen_ids, hit_cap)
  out/s2/{HX,Q9}_{s2,s2f}_NN.jsonl         (prompt_ids per rid; both arms must hold the same prompt and seed)
Token ids (q35_4b_w4awqclipstd_bf16/tokenizer.json, added_tokens): </think> 248069, <|im_end|> 248046, <|endoftext|> 248044 (= tok.eos_token_id).
In the stage-2 driver the stop set is (<|im_end|>, eos); every closed HX row ends with <|im_end|>.

Sets (a pair = one item, both arms generated from the same prompt and seed):
  P  primary   Q9-only-cap pairs (Q9 hit the 16,384 cap, HX closed): forced text = the HX generation.         arms EX HX Q9 Q9x2 Q9xH Q9fc
  B  control   both-closed sample (20 pairs: 5 MATH + 15 Zebra, rng 1874, both close points in [4000, 15600]):
               forced text = the HX generation (Bh) AND the Q9 generation (Bq): the two texts carry opposite sampling selection.  arms EX HX Q9
  M  mirror    HX-only-cap pairs (HX capped, Q9 closed): forced text = the Q9 generation.                     arms EX HX Q9
  O  own       Q9-only-cap pairs, forced text = the Q9 (capped) generation: missed closes on the failing trajectory.  arms EX HX Q9
Rows (all forced along the text from the first decode write; t_b = 1, after = 'forced', n_end = len(text)):
  EX    stopq@all at decode write 1: exact fp32 GDN recurrence from the stored prompt-end state (the same prompt-end encode every arm has)
  HX    deployed HX1017+quad path (no hook)
  Q9    hook arm QB (hook187s4): engine convention 'stored' checkpoint (no boundary re-encode), commit every 9 writes (writes 9, 18, ...)
  Q9x2  Q9 + after every write the 2-bit heads' state := EX's state (same batch)       -> is the closing deficit carried by 2-bit heads?
  Q9xH  Q9 + after every write the >2-bit heads' state := EX's state                   -> complement
  Q9fc  Q9 + a commit forced at write c - 1 (c = HX close index), then the 9-period restarts -> the closing read sees a fresh checkpoint (phase 0)
  smoke only: Q9s (hook187 per-row 'Q' arm, init stored; klref = the Q9 row: batched vs per-row parity), Q9xA (all heads := EX; KL to EX must be ~0)
Jobs: groups (pair x text) kept whole (KL and restore need the EX row in the batch), packed by text length (longest first) up to --rows rows per job (default 114);
tier a = P + B (decisive), tier b = M + O (secondary).
usage: mkspecs187s4.py C_ROOT OUTDIR [--rows 114]     C_ROOT = /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187 (or the container path)
  writes OUTDIR/pairs_s4.json, OUTDIR/specs/s4a_NN.json, s4b_NN.json, s4smoke_00.json, OUTDIR/specs/s4_manifest.json"""
import json, glob, os, sys, hashlib, argparse
import numpy as np

TE, IM, EOT = 248069, 248046, 248044
ALL = ','.join(map(str, range(24)))
SQ = [f'stopq@{ALL}']
P_COMMIT = 9
ARMS_P = ('EX', 'HX', 'Q9', 'Q9x2', 'Q9xH', 'Q9fc')
ARMS_C = ('EX', 'HX', 'Q9')
B_N = dict(math=5, zebra=15); B_LO, B_HI = 4000, 15600; B_SEED = 1874


def load(root):
    R = {}
    for arm in ('HX', 'Q9'):
        for t in ('math', 'zebra'):
            for l in open(f'{root}/results/rows_{arm}_{t}.jsonl'):
                r = json.loads(l); R.setdefault(r['id'], {})[arm] = r
    PR = {}
    for f in sorted(glob.glob(f'{root}/out/s2/*_s2*_[0-9][0-9].jsonl')):
        arm = os.path.basename(f).split('_')[0]
        for l in open(f):
            r = json.loads(l)
            if r['rid'] not in R: continue
            PR.setdefault(r['rid'], {})[arm] = r
    for i, d in R.items():
        assert set(d) == {'HX', 'Q9'}, ('pair incomplete', i)
        assert i in PR and set(PR[i]) == {'HX', 'Q9'}, ('prompt source missing', i)
        assert PR[i]['HX']['prompt_ids'] == PR[i]['Q9']['prompt_ids'] and PR[i]['HX']['seed'] == PR[i]['Q9']['seed'], ('pair prompt/seed differ', i)
        for a in ('HX', 'Q9'):
            assert PR[i][a]['gen'] == d[a]['gen_ids'], ('rows file gen != stage-2 output gen', i, a)
            assert len(PR[i][a]['prompt_ids']) == d[a]['prompt_len'], ('prompt length', i, a)
    return R, PR


def first(g, tok):
    return g.index(tok) if tok in g else None


def text_info(g):
    return dict(n=len(g), c=first(g, TE), te_all=[j for j, x in enumerate(g) if x == TE][:8], last=g[-1], closed=g[-1] in (IM, EOT))


def pairs(R):
    cat = {}
    for i, d in R.items(): cat.setdefault((d['HX']['hit_cap'], d['Q9']['hit_cap']), []).append(i)
    P = sorted(cat[(False, True)]); M = sorted(cat[(True, False)]); both = sorted(cat[(False, False)])
    rng = np.random.default_rng(B_SEED); B = []
    for t in ('math', 'zebra'):
        pool = [i for i in both if R[i]['HX']['task'] == t
                and all(first(R[i][a]['gen_ids'], TE) is not None and B_LO <= first(R[i][a]['gen_ids'], TE) <= B_HI for a in ('HX', 'Q9'))]
        B += sorted(rng.choice(pool, size=B_N[t], replace=False).tolist())
    return P, M, B, {f'{k[0]}_{k[1]}': len(v) for k, v in cat.items()}


def group_rows(gname, setn, rid, text_arm, R, PR, arms, extra_smoke=False):
    d = R[rid]; g = d[text_arm]['gen_ids']; ti = text_info(g); pr = PR[rid]['HX']
    c = ti['c'] if ti['c'] is not None else (ti['n'] - 1 if ti['closed'] else None)
    out = []
    names = list(arms) + (['Q9s', 'Q9xA'] if extra_smoke else [])
    for an in names:
        r = dict(rid=f'{gname}_{an}', group=gname, prompt_ids=pr['prompt_ids'], hist=g, kind='Q', t_b=1, after='forced', sched=[],
                 actions=SQ if an != 'HX' else [], seed=pr['seed'], n_end=len(g), klref=None if an == 'EX' else f'{gname}_EX',
                 meta=dict(set=setn, pair=rid, text=text_arm, task=d['HX']['task'], arm=an, c=c, c_is_te=ti['c'] is not None, n=ti['n'],
                           closed=ti['closed'], hx_cap=d['HX']['hit_cap'], q9_cap=d['Q9']['hit_cap']))
        if an.startswith('Q9'):
            cfg = dict(kind='QB', p=P_COMMIT, t0=1)
            if an == 'Q9x2': cfg.update(restore='2', exr=f'{gname}_EX')
            if an == 'Q9xH': cfg.update(restore='hi', exr=f'{gname}_EX')
            if an == 'Q9xA': cfg.update(restore='all', exr=f'{gname}_EX')
            if an == 'Q9fc':
                assert c is not None and c >= 2, ('forced commit needs a close index', gname)
                cfg.update(fc=c - 1)
            if an == 'Q9s': cfg = dict(kind='Q', p=P_COMMIT, t0=1, init='stored'); r['klref'] = f'{gname}_Q9'
            r['arm187'] = cfg
        out.append(r)
    return out


def pack(groups, rows_max):
    groups = sorted(groups, key=lambda z: -z[1][0]['n_end']); jobs = []
    for g in groups:
        for j in jobs:
            if len(j) + len(g[1]) <= rows_max: j.extend(g[1]); break
        else: jobs.append(list(g[1]))
    return jobs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('outdir'); ap.add_argument('--rows', type=int, default=114)
    a = ap.parse_args()
    R, PR = load(a.root); P, M, B, counts = pairs(R)
    assert len(P) == 37 and len(M) == 16, ('r32 counts changed', len(P), len(M))
    desc = lambda i, ta: dict(pair=i, task=R[i]['HX']['task'], text=ta, **text_info(R[i][ta]['gen_ids']),
                              hx=dict(cap=R[i]['HX']['hit_cap'], n=len(R[i]['HX']['gen_ids']), c=first(R[i]['HX']['gen_ids'], TE)),
                              q9=dict(cap=R[i]['Q9']['hit_cap'], n=len(R[i]['Q9']['gen_ids']), c=first(R[i]['Q9']['gen_ids'], TE)),
                              first_div=next((j for j, (x, y) in enumerate(zip(R[i]['HX']['gen_ids'], R[i]['Q9']['gen_ids'])) if x != y), None))
    lst = dict(source=a.root, token_ids=dict(think_end=TE, im_end=IM, eos=EOT), counts_by_cap_HX_Q9=counts,
               P=[desc(i, 'HX') for i in P], M=[desc(i, 'Q9') for i in M], B=[desc(i, 'HX') for i in B] + [desc(i, 'Q9') for i in B],
               O=[desc(i, 'Q9') for i in P], B_rule=dict(n=B_N, close_range=[B_LO, B_HI], seed=B_SEED))
    os.makedirs(f'{a.outdir}/specs', exist_ok=True)
    json.dump(lst, open(f'{a.outdir}/pairs_s4.json', 'w'), indent=1)
    ga = [(f'Ph_{i}', group_rows(f'Ph_{i}', 'P', i, 'HX', R, PR, ARMS_P)) for i in P]
    ga += [(f'B{t[0].lower()}_{i}', group_rows(f'B{t[0].lower()}_{i}', 'B', i, t, R, PR, ARMS_C)) for i in B for t in ('HX', 'Q9')]
    gb = [(f'Mq_{i}', group_rows(f'Mq_{i}', 'M', i, 'Q9', R, PR, ARMS_C)) for i in M]
    gb += [(f'Oq_{i}', group_rows(f'Oq_{i}', 'O', i, 'Q9', R, PR, ARMS_C)) for i in P]
    man = []
    for tier, gs in (('s4a', ga), ('s4b', gb)):
        for k, rows in enumerate(pack(gs, a.rows)):
            fn = f'{a.outdir}/specs/{tier}_{k:02d}.json'; json.dump(dict(rows=rows, plan='HX1017'), open(fn, 'w'))
            man.append(dict(job=f'{tier}_{k:02d}', rows=len(rows), groups=len({r['group'] for r in rows}), max_len=max(r['n_end'] for r in rows),
                            sum_len=sum(r['n_end'] for r in rows), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
    sm = min(P, key=lambda i: len(R[i]['HX']['gen_ids']))
    rows = group_rows(f'Ph_{sm}', 'P', sm, 'HX', R, PR, ARMS_P, extra_smoke=True)
    fn = f'{a.outdir}/specs/s4smoke_00.json'; json.dump(dict(rows=rows, plan='HX1017'), open(fn, 'w'))
    man.append(dict(job='s4smoke_00', rows=len(rows), groups=1, max_len=rows[0]['n_end'], sum_len=sum(r['n_end'] for r in rows),
                    sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
    json.dump(man, open(f'{a.outdir}/specs/s4_manifest.json', 'w'), indent=1)
    for m in man: print(m)
    print('pairs: P', len(P), 'M', len(M), 'B', len(B), 'counts', counts)


if __name__ == '__main__': main()
