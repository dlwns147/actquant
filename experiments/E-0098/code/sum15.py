"""E-0098 exec_15: markdown tables from the pulled gs15 results (results/exec_15/gs15/...). usage: sum15.py <root> > results/exec_15/tables.md
Sections: oracle (known_*), same-input compare (cmp_*), teacher forcing (new_*), speed (prof_*), 8K MATH smoke (math8k_*)."""
import glob, json, os, sys

R = sys.argv[1]
J = lambda f: json.load(open(f))
print('### Oracle (a): stored state / queue vs the codec applied to the kernel\'s own pre-encode values (check=True, 4 items, B 4, tier 8)')
print('| arm | dir | tokens per item | heads differing | values differing | max code step | heads <= 1 step / > 1 step | queue differ / values | join differ |')
print('|---|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{R}/**/known/known_*.json', recursive=True)):
    d = J(f); m = d['mism']
    print(f"| {d['arm']} | {f.split('/')[-3]} | {d['lens']} | {m['state_heads_differ']} / {m['state_heads']} ({100 * m['state_heads_differ'] / max(1, m['state_heads']):.2f} %) | "
          f"{100 * m['state'] / max(1, m['state_values']):.4f} % | {m.get('code_step_max', '-')} | {m.get('heads_le1step', '-')} / {m.get('heads_gt1step', '-')} | "
          f"{m['queue']} / {m['queue_values']} | {m['join']} / {m['join_values']} |")
print('\n### Same-input compare: engine98j path on a clone of the store vs the fused step, every decode call (4 items)')
print('| arm | dir | tokens per item | calls | o max abs (ref max) | o values differing | state heads differing | state max rel to head max | queue values differing (max abs) |')
print('|---|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{R}/**/cmp/cmp_*.json', recursive=True)):
    d = J(f); c = d['cmp']
    if not c or 'o_values' not in c: continue
    print(f"| {d['arm']} | {f.split('/')[-3]} | {d['lens']} | {c['calls']} | {c['o_max_abs']:.3g} ({c['o_ref_max']:.3g}) | {100 * c['o_differ'] / max(1, c['o_values']):.3f} % | "
          f"{100 * c['heads_differ'] / max(1, c['heads']):.2f} % | {c['st_max_rel_head']:.3g} | {100 * c['q_differ'] / max(1, c['q_values']):.2f} % ({c['q_max_abs']:.3g}) |")
print('\n### Teacher forcing (b): engine98k forced to engine98j\'s sampled tokens, 8 items x 1,024 (acc15)')
print('| arm | dir | run | steps | top-1 agree | mean abs dlogit | max abs dlogit | per-item top-1 (min..max) | ref margin at disagreements (max) | B8 vs mix mean / max |')
print('|---|---|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{R}/**/acc/new_*.json', recursive=True)):
    d = J(f)
    bc = d.get('B8_vs_mix', {}); bm = max((v['max_abs'] for v in bc.values()), default=None); bmean = (sum(v['mean_abs'] for v in bc.values()) / len(bc)) if bc else None
    for run, x in d['runs'].items():
        a = x['agg']; it = [v for v in x['items'].values() if v.get('n')]
        mg = max((max(v['ref_margin_at_disagree'] or [0]) for v in it), default=0)
        print(f"| {d['case']} | {f.split('/')[-3]} | {run} | {a['steps']} | {100 * a['top1_agree']:.2f} % | {a['mean_abs']:.4f} | {a['max_abs']:.3g} | "
              f"{100 * min(v['top1_agree'] for v in it):.1f}..{100 * max(v['top1_agree'] for v in it):.1f} % | {mg:.3g} | "
              f"{'' if bmean is None else f'{bmean:.4f} / {bm:.3g}'} |")
print('\n### Speed: step ms (GPU, median) / tok/s of the live rows per tier; prof15, B = MF rows, staggered caps (rows: E-0090 items; MF 256 runs had 200 items)')
print('| arm | engine | L0 | MF | 128 (or MF) | 64 | 32 | 16 | 8 | peak GiB | gpu | attn splits per tier (E98K_SPL) | dir |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{R}/**/prof_*.json', recursive=True)):
    d = J(f); t = d['tiers']
    cells = []
    for live in (str(d['MF']), '64', '32', '16', '8'):
        v = t.get(live); cells.append('-' if v is None else f"{v['step_ms']:.1f} / {v['tok_per_s']:.0f}")
    if d['MF'] != 128: cells = cells[:1] + [(f"{t['128']['step_ms']:.1f} / {t['128']['tok_per_s']:.0f} @128" if '128' in t else '-')] + cells[1:4]
    ek = (d.get('conf') or {}).get('e98k') or {}
    print(f"| {d['case']} | {d['engine']} | {d['L0']} | {d['MF']} | " + ' | '.join(cells) + f" | {d['peak_gib']:.1f} | {d['gpu'].replace('NVIDIA ', '')} | {'on' if ek.get('spl') else 'off'} | {f.split('/')[-3]}/{f.split('/')[-2]} |")
print('\n### 8K MATH smoke (c): 100 items (E-0090 0-99), cap 8,192, engine98k (new) vs engine98j (ref), paired')
print('| arm | n | acc new | acc ref | diff | 95 % CI (bootstrap) | new only / ref only | identical tokens | mean tokens new / ref |')
print('|---|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{R}/**/math8k_*.json', recursive=True)):
    d = J(f)
    print(f"| {d['case']} | {d['n']} | {d['acc_new']:.3f} | {d['acc_ref']:.3f} | {d['diff']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | {d['new_only']} / {d['ref_only']} | "
          f"{d['identical_tokens']} | {d['mean_tokens_new']:.0f} / {d['mean_tokens_ref']:.0f} |")
