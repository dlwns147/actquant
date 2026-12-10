"""E-0085 scorer + tables. python code/finalize85.py <raw dir> <dest> [--n_math 100 --n_long 50]. Exit 4 if a cell is short (tables still written).
MATH: E-0074 mathscore.score_ids with Qwen3-8B token ids (credit needs the stop before the cap and </think>). Long tasks: E-0083 scorers on the
text after </think> (thinking; no </think> = 0) or on the whole text (no thinking)."""
import argparse, collections, json, os, sys
import numpy as np
import mathscore as M, tasks85 as T
from hybridquant.eval import repeat_ratio
from transformers import AutoTokenizer
M.THINK_END, M.IM_END, M.EOT = 151668, 151645, 151643
ARMS = ['fp16', 'w4kv4', 'w4kv3', 'w4kv2', 'knap5.155', 'grid5.155']
CELLS = [('math', 'math'), ('long_think', 'vt'), ('long_think', 'json_kv'), ('long_nothink', 'vt'), ('long_nothink', 'json_kv')]


def paired(a, b, boot=10000):
    """mean(a - b) over common units, bootstrap 95% interval, wins, losses, sd, n for a 5-point effect (80% power, two-sided 5%)."""
    k = sorted(set(a) & set(b))
    if not k: return None
    d = np.array([a[x] - b[x] for x in k], float); r = np.random.default_rng(0); bs = d[r.integers(0, len(d), (boot, len(d)))].mean(1); sd = d.std(ddof=1) if len(d) > 1 else 0.
    return dict(n=len(k), diff=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), wins=int((d > 0).sum()), losses=int((d < 0).sum()), sd=float(sd), n_for_5pt=int(np.ceil((2.8 * sd / .05) ** 2)))


def score(x, tok):
    if x['endpoint'] == 'math':
        g = list(x['gen_ids'])
        if x['stop'] == M.EOT: g[-1] = M.IM_END
        r = M.score_ids(g, x['gold'], x['cap'], lambda t: tok.decode(t, skip_special_tokens=False))
        return float(r['correct']), r['ftype'], r['answer']
    th = x['endpoint'] == 'long_think'; t = x['text']; closed = '</think>' in t
    s = T.score(x['task'], t.split('</think>', 1)[1] if th and closed else t, x['gold']) if (closed or not th) else 0.
    cap = x['hit_cap']
    ft = ('cap_open_think' if th and not closed else 'cap_after_think' if th else 'cap_' + ('correct' if s == 1 else 'wrong')) if cap else 'stop_open_think' if th and not closed else 'correct' if s == 1 else 'partial' if s > 0 else 'wrong'
    return s, ft, (t.split('</think>', 1)[-1] if closed or not th else '').strip()[-200:]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('raw'); ap.add_argument('dest'); ap.add_argument('--n_math', type=int, default=100); ap.add_argument('--n_long', type=int, default=50); a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); rows = {}; short = []
    for arm in ARMS:
        for ep in ('math', 'long_think', 'long_nothink'):
            fn = f'{a.raw}/{arm}_{ep}.jsonl'
            for x in (json.loads(l) for l in open(fn)) if os.path.exists(fn) else ():
                s, ft, ans = score(x, tok); m = np.array(x['margins']); x.update(score=s, ftype=ft, answer=ans, rep=repeat_ratio(x['gen_ids']), margin_median=float(np.median(m)), low_margin_frac=float((m < .5).mean()),
                    mean_lp=float(np.mean(x['lps'])), ent_mean=float(np.mean(x['ents'])))
                rows[(ep, x['task'], arm, x['id'])] = x
    pu = open(f'{a.dest}/per_unit.jsonl', 'w'); ou = open(f'{a.dest}/outputs.jsonl', 'w')
    for (ep, t, arm, i), x in rows.items():
        by = dict(endpoint=ep, task=t, cell=f'{ep}/{t}')
        if x['level']: by['level'] = x['level']
        for mt, v in (('acc', x['score']), ('cap', float(x['hit_cap'])), ('tokens', x['n_tokens'])): pu.write(json.dumps(dict(metric=mt, group=arm, unit=f'{ep}|{i}', value=v, by=by)) + '\n')
        ou.write(json.dumps({k: x[k] for k in ('arm', 'endpoint', 'task', 'id', 'level', 'subject', 'gold', 'score', 'ftype', 'answer', 'n_tokens', 'hit_cap', 'prompt_len', 'rep', 'margin_median', 'low_margin_frac', 'mean_lp', 'ent_mean', 'first_margin', 'gold_first_lp', 'sec_prefill', 'sec_decode', 'text')}) + '\n')
    pu.close(); ou.close(); md = []; metrics = {}; ex = []
    tim = [json.loads(l) for l in open(f'{a.raw}/timing.jsonl')] if os.path.exists(f'{a.raw}/timing.jsonl') else []
    for ep, t in CELLS:
        C = {arm: {i: x for (e, tt, ar, i), x in rows.items() if (e, tt, ar) == (ep, t, arm)} for arm in ARMS}; want = a.n_math if t == 'math' else a.n_long
        for arm in ARMS:
            if len(C[arm]) != want: short.append(f'{ep}/{t}/{arm}: {len(C[arm])} of {want}')
        fin = set.intersection(*[{i for i, x in C[arm].items() if not x['hit_cap']} for arm in ARMS])
        md += [f'\n## {ep} / {t}  (finished in every arm, post-treatment: n = {len(fin)})', '', '| arm | n | acc | cap rate | tokens mean / median | acc, finished in all (post-treatment) | margin med | margin < .5 | mean lp | vs fp16 [95%] w/l | vs W4+KV4 [95%] w/l | n for 5 pt (vs KV4) | types |', '|' + '---|' * 13]
        S = {arm: {i: x['score'] for i, x in C[arm].items()} for arm in ARMS}; mean = lambda v: float(np.mean(v)) if len(v) else float('nan')
        f = lambda p: '-' if p is None else f"{100 * p['diff']:+.1f} [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}] {p['wins']}/{p['losses']}"
        for arm in ARMS:
            X = list(C[arm].values())
            if not X: continue
            p0, p4 = paired(S[arm], S['fp16']) if arm != 'fp16' else None, paired(S[arm], S['w4kv4']) if arm != 'w4kv4' else None; tk = [x['n_tokens'] for x in X]
            rec = dict(n=len(X), acc=mean([x['score'] for x in X]), cap_rate=mean([x['hit_cap'] for x in X]), tokens_mean=mean(tk), tokens_median=float(np.median(tk)), acc_finished_all=mean([C[arm][i]['score'] for i in fin]), n_finished_all=len(fin),
                       loops=sum(x['rep'] > .5 for x in X), vs_fp16=p0, vs_w4kv4=p4, types=dict(collections.Counter(x['ftype'] for x in X)))
            metrics[f'{ep}/{t}/{arm}'] = rec
            md.append(f"| {arm} | {rec['n']} | {100 * rec['acc']:.1f} | {100 * rec['cap_rate']:.0f}% | {rec['tokens_mean']:.0f} / {rec['tokens_median']:.0f} | {100 * rec['acc_finished_all']:.1f} | {mean([x['margin_median'] for x in X]):.2f} | {mean([x['low_margin_frac'] for x in X]):.3f} | {mean([x['mean_lp'] for x in X]):.3f} | {f(p0)} | {f(p4)} | {p4['n_for_5pt'] if p4 else '-'} | {rec['types']} loops {rec['loops']} |")
            ex.append(f'\n## {ep} / {t} / {arm}')
            for nm, want_s in (('win', 1.), ('loss', None)):
                y = next((x for x in X if (x['score'] == 1 if want_s else x['score'] < 1)), None)
                if y: ex.append(f"- **{nm}** {y['id']} · {y['ftype']} · {y['n_tokens']} tokens · median margin {y['margin_median']:.2f} · mean lp {y['mean_lp']:.2f} · gold {str(y['gold'])[:120]!r}\n  - tail: {y['text'][-350:]!r}")
        if t == 'math':
            md += ['', '| arm | ' + ' | '.join(lv := sorted({x['level'] for x in C['fp16'].values()})) + ' |', '|' + '---|' * (len(lv) + 1)] + [f'| {arm} | ' + ' | '.join(f"{100 * mean([x['score'] for x in C[arm].values() if x['level'] == l]):.1f}" for l in lv) + ' |' for arm in ARMS]
            md += ['', '| arm | ' + ' | '.join(sj := sorted({x['subject'] for x in C['fp16'].values()})) + ' |', '|' + '---|' * (len(sj) + 1)] + [f'| {arm} | ' + ' | '.join(f"{100 * mean([x['score'] for x in C[arm].values() if x['subject'] == l]):.0f} (n{sum(x['subject'] == l for x in C[arm].values())})" for l in sj) + ' |' for arm in ARMS]
    md += ['\n## Seconds per item (wall of the endpoint / items; batch size in the row)', '', '| arm | endpoint | cap | n | batch | s/item | peak GiB |', '|' + '---|' * 7] + [f"| {x['arm']} | {x['endpoint']} | {x['cap']} | {x['n']} | {x['B']} | {x['sec_per_item']:.1f} | {x['peak_gib']:.0f} |" for x in tim]
    open(f'{a.dest}/tables.md', 'w').write('\n'.join(md) + '\n'); open(f'{a.dest}/examples.md', 'w').write('\n'.join(ex) + '\n'); json.dump(dict(metrics=metrics, short=short), open(f'{a.dest}/metrics.json', 'w'), indent=1)
    print('\n'.join(md)); print('SHORT:', short); sys.exit(4 if short else 0)
