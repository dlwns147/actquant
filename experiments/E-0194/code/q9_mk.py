"""q9_mk.py (json only): specs of the 9B from E-0194/q9/text/texts.jsonl -> E-0194/q9/specs/. Prompts as for the 4B, in this order, replaced by spare dEE prompts where the 9B's text is too short (printed).
  law.json   16 texts x (P, T, X) = 48 rows, 2,048 tokens each (= E-0191 sp_HX1017.json: the 4B's 16 law prompts first)
  rsr.json   24 histories, 1,281 tokens (the 24 calibration prompts first); rows in the deployed codec state, no action
  gate.json  8 long texts x (P, T, X) = 24 rows, 8,192 tokens; prompts in neither list above
Lengths and ids only; nothing is graded."""
import json, os, sys
A = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop'; Q = A + '/E-0194/q9'
T = {x['hid']: x for x in map(json.loads, open(Q + '/text/texts.jsonl'))}
law4 = [x['meta']['text'] for x in json.load(open(A + '/E-0191/specs/sp_HX1017.json'))['rows'] if x['meta']['arm'] == 'P']
cal4 = [h for h, x in T.items() if x['set'] == 'cal']; spare = [h for h, x in T.items() if x['set'] == 'dEE' and h not in law4]
assert len(law4) == 16 and len(cal4) == 24


def pick(first, n, need, used, task=None):
    got = [h for h in first if len(T[h]['gen']) >= need and h not in used]
    for h in spare:
        if len(got) >= n: break
        if h not in used and h not in got and len(T[h]['gen']) >= need and (task is None or T[h]['task'] == task): got.append(h)
    assert len(got) >= n, ('too few texts of', need, len(got), n)
    return got[:n]


law = pick(law4, 16, 2048, set(), 'math'); rsr = pick(cal4, 24, 1281, set(law)); gate = pick(spare, 8, 8192, set(law) | set(rsr) | set(law4))
print('[q9mk] law: replaced', len(set(law) - set(law4)), 'of 16; rsr: replaced', len(set(rsr) - set(cal4)), 'of 24; gate:', gate, {T[h]['task'] for h in gate})


def arms(hids, n):
    return [dict(rid=f'{h}_{a}', group=h, kind='Q', t_b=1, actions=[], sched=[[1, ['rsr' if a != 'X' else 'stopq']]], after='forced', seed=1, n_end=n, klref=None,
                 meta=dict(arm=a, src='r_D', text=h, inj=n), prompt_ids=T[h]['prompt_ids'], hist=T[h]['gen'][:n]) for h in hids for a in ('P', 'T', 'X')]


os.makedirs(Q + '/specs', exist_ok=True)
w = lambda n, rows: json.dump(dict(rows=rows), open(f'{Q}/specs/{n}.json', 'w'))
w('law', arms(law, 2048)); w('gate', arms(gate, 8192))
w('rsr', [dict(rid=f'{h}_R0', group=h, kind='Q', t_b=1024, actions=[], sched=[], after='forced', seed=185000 + i, n_end=1281, klref=None, meta=dict(hid=h), prompt_ids=T[h]['prompt_ids'], hist=T[h]['gen'][:1281]) for i, h in enumerate(rsr)])
print('[q9mk] specs law 48 rows, gate 24, rsr 24')
