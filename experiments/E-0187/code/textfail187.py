"""textfail187.py: what goes wrong in the text? CPU, existing Zebra generations (546 items x EE / HX / Q9 / A8), exploratory (ideas i3, T1).
Per text: clue quotes ("Clue N: <quote>") matched to the prompt clue N (verbatim / of another clue / altered), one-line house-attribute assertions without hypothetical words checked
against gold (first correct, repeat, false, flip = a cell last asserted correctly now asserted false), hesitation markers, and t_solve = first point where the running grid
(last assertion per cell) has >= 80 % of cells and none false. Positions: characters scaled to tokens. Limits: regex; false assertions inside an open case branch are counted in every arm alike."""
import json, re, sys
import numpy as np
from tokenizers import Tokenizer
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; ARMS = ('EE', 'HX', 'Q9', 'A8')
T = Tokenizer.from_file(D + 'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
norm = lambda s: re.sub(r'[^a-z0-9 ]+', '', s.lower().replace('-', ' ')).strip()
HYP = re.compile(r"\b(if|assume|assuming|suppose|case|option|scenario|could|might|may|maybe|possib|either|or|cannot|can't|not|isn't|try|test|hypothes|would|should|unless|contradict|wait)\w*|≠|!=|\?|/", re.I)
MARK = re.compile(r"\b(wait|but|alternatively|however|actually|hmm|let me re|let's re|re-?read|re-?check|double.?check)\b", re.I)
QU = re.compile(r'clue\s*#?(\d+)\s*(?:\([^)]{0,30}\))?\**\s*[:：]\**\s*["“*]*([^\n"”*]{15,220})', re.I)
def prompts():
    P = {}
    for i in range(8):
        for x in json.load(open(D + f'E-0187/specs/ex_0{i}.json'))['rows']:
            if x['meta']['task'] == 'zebra':
                t = T.decode(x['prompt_ids'], skip_special_tokens=False).split('# Puzzle to Solve')[1]; c = t.split('## Clues:')[1].split('# Instruction')[0]
                P[x['group']] = ({int(a): b.strip() for a, b in re.findall(r'^(\d+)\. (.+)$', c, re.M)}, x['meta'])
    return P
def lev_ok(q, c):
    q, c = norm(q), norm(c); return len(q) >= 12 and (c.startswith(q) or q.startswith(c) or q in c)
def feats(r, clues, gold):
    t = r['text']; n = r['n_gen']; sc = n / max(len(t), 1); hd = gold['header'][1:]; G = {(int(w[0]), a): norm(v) for w in gold['rows'] for a, v in zip(hd, w[1:])}
    val = {}; [val.setdefault(v, a) for (h, a), v in G.items()]; vals = sorted(val, key=len, reverse=True)
    o = dict(n=n, cap=float(r['hit_cap']), quotes=0, q_verb=0, q_swap=0, q_alt=0, correct_new=0, repeat=0, false=0, flip=0, marks=len(MARK.findall(t)))
    alt = []
    for m in QU.finditer(t):
        k = int(m[1]); q = m[2]
        if k not in clues or HYP.search(q): continue
        words = set(norm(q).split()); cw = set(norm(clues[k]).split())
        if len(words & cw) < 3 and not any(len(words & set(norm(c).split())) >= 5 for c in clues.values()): continue        # not a quotation
        if not re.search(r'\b(the|is)\b', q): continue
        o['quotes'] += 1
        if lev_ok(q, clues[k]): o['q_verb'] += 1
        elif any(lev_ok(q, c) for j, c in clues.items() if j != k): o['q_swap'] += 1
        else: o['q_alt'] += 1; alt.append((k, q))
    cur = {}; seen = set(); ts = None; th = t.find('</think>'); pos = 0; house = None
    for line in t.split('\n'):
        p0 = pos; pos += len(line) + 1
        if th >= 0 and p0 > th: break
        for s in re.split(r'(?<=[.;])\s|→|->', line):
            hs = set(re.findall(r'\b(?:house|h)\s*#?(\d)\b', s, re.I)); ns = ' ' + norm(s) + ' '
            if len(hs) != 1 or HYP.search(s): continue
            h = int(next(iter(hs))); f = [v for v in vals if ' ' + v + ' ' in ns]; by = {}
            for v in f: by.setdefault(val[v], []).append(v)
            for a, vs in by.items():
                if len(vs) != 1 or (h, a) not in G or re.search(r'\b(left|right|next|between|neighbor)', s, re.I): continue
                c = (h, a); ok = G[c] == vs[0]
                if ok:
                    o['repeat' if c in seen else 'correct_new'] += 1; seen.add(c)
                else:
                    o['false'] += 1; o['flip'] += c in cur and cur[c]
                cur[c] = ok
        if ts is None and len(cur) >= .8 * len(G) and all(cur.values()): ts = p0 * sc
    o['solved'] = float(ts is not None); o['t_solve'] = ts if ts is not None else np.nan; o['after'] = n - ts if ts is not None else np.nan; o['closed'] = float(th >= 0)
    return o, alt
if __name__ == '__main__':
    P = prompts(); F = {}; ALT = {}
    for a in ARMS:
        for r in map(json.loads, open(D + f'E-0187/results/rows_{a}_zebra.jsonl')): F[a, r['id']], ALT[a, r['id']] = feats(r, *[(x[0], x[1]['gold']) for x in [P[r['id']]]][0])
    ids = sorted(P); assert len(ids) == 546; rng = np.random.default_rng(0); ix = rng.integers(0, 546, (4000, 546)); K = list(F['EE', ids[0]])
    A = {a: {k: np.array([F[a, i][k] for i in ids], float) for k in K} for a in ARMS}
    def ci(x, y): d = x - y; b = d[ix].mean(1); return f'{d.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]'
    print('per text means'); [print(f'{k:12s}', ' '.join(f'{a} {np.nanmean(A[a][k]):9.2f}' for a in ARMS)) for k in K]
    print('pooled rates'); 
    for nm, u, v in (('altered quote / quote', 'q_alt', 'quotes'), ('swapped quote / quote', 'q_swap', 'quotes'), ('false / 1K tok', 'false', 'n'), ('flip / 1K tok', 'flip', 'n'), ('repeat / 1K tok', 'repeat', 'n'), ('quotes / 1K tok', 'quotes', 'n'), ('marks / 1K tok', 'marks', 'n')):
        s = 1000 if v == 'n' else 1; print(f'{nm:24s}', ' '.join(f'{a} {s * A[a][u].sum() / A[a][v].sum():.4f}' for a in ARMS), '| HX-EE', '[%.4f, %.4f]' % tuple(np.percentile(s * (A['HX'][u][ix].sum(1) / A['HX'][v][ix].sum(1) - A['EE'][u][ix].sum(1) / A['EE'][v][ix].sum(1)), [2.5, 97.5])))
    both = np.array([all(F[a, i]['solved'] for a in ARMS) for i in ids]); print('solved in all arms', both.sum()); 
    for a in ('HX', 'Q9', 'A8'):
        b = (A[a]['solved'] > 0) & (A['EE']['solved'] > 0); j = rng.integers(0, b.sum(), (4000, b.sum())); out = []
        for k in ('t_solve', 'after', 'n'): d = (A[a][k] - A['EE'][k])[b]; m = d[j].mean(1); out.append(f'{k} {d.mean():+.0f} [{np.percentile(m, 2.5):+.0f}, {np.percentile(m, 97.5):+.0f}]')
        print(a, '- EE, both solved', b.sum(), ' | '.join(out))
    for a in ARMS:
        c = A[a]['cap'] > 0; print(a, 'caps', int(c.sum()), 'of which grid already right at some point', int((A[a]['solved'][c] > 0).sum()), 'false>0 before', int((A[a]['false'][c] > 0).sum()), 'mean tokens after', np.nanmean(A[a]['after'][c]).round())
    for k in ('false', 'flip', 'q_alt', 'repeat', 'quotes', 'marks'): print('HX-EE per text', k, ci(A['HX'][k], A['EE'][k]))
    json.dump(dict(ids=ids, feats={a: [F[a, i] for i in ids] for a in ARMS}), open('experiments/E-0187/results/textfail187.json', 'w'))
    if len(sys.argv) > 1:
        for a in ARMS: print(a, [(i, x, P[i][0][x[0]]) for i in ids for x in ALT[a, i]][:6])
