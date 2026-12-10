"""E-0093 step 13 verdict table from results/s13/{acc_*,bench_*}.json (arms missing = pending). -> results/s13/verdict_table.md"""
import json, os, statistics as st
O = '/SSD/actquant_rloop/work/rloop/experiments/E-0093/results/s13'; L = []
J = lambda f: json.load(open(f'{O}/{f}')) if os.path.exists(f'{O}/{f}') else None
for arm in ['kv4', 'kv3', 'kv2p']:
    d = J(f'acc_{arm}.json')
    if not d: L.append(f'### {arm}: acc_{arm}.json missing (pending)\n'); continue
    L.append(f'### {arm}  (peak {d["peak_gib"]:.1f} GiB, state: {d["state"]}, nan_steps {d["nan_steps"]})')
    L.append(f'- pass flags: {d["pass"]}; wcheck {d["wcheck"]}; storage_check {json.dumps(d["storage_check"])}')
    L.append('- bitwise B8/24/50: ' + ' / '.join(str(d['bitwise'][b]['bitwise']) for b in ['8', '24', '50']) + '; graph B50/B1: ' + ' / '.join(str(d['graph'][b]['bitwise']) for b in ['50', '1']) + '; graph info ' + json.dumps({b: d['graph'][b]['info'] for b in d['graph']}))
    L.append('\n| prompt | len | first div | max gap before div | mean gap | argmax agree | ref/pk margin at div | gap step1..3 |\n|---|---|---|---|---|---|---|---|')
    for r in d['pk_vs_ref']:
        L.append(f'| {r["prompt"]} | {r["len"]} | {r["first_divergence"]} | {r["max_gap_to_div"]} | {r["mean_gap_to_div"]} | {r["argmax_agree"]} | {r["ref_margin_at_div"]} / {r["pk_margin_at_div"]} | {r["gap_first8"][1:4]} |')
    g1 = [r['gap_first8'][1] for r in d['pk_vs_ref']]
    L.append(f'\nstep-1 gap: median {st.median(g1):.3f}, min {min(g1):.3f}, max {max(g1):.3f}; step-0 gaps {set(r["step0_gap"] for r in d["pk_vs_ref"])}\n')
L.append('### bench B 50, 32K cap, n 1024\n\n| run | tok/s | peak GiB | layout GiB | peak-layout GiB | graph |\n|---|---|---|---|---|---|')
for arm in ['kv4', 'kv3', 'kv2p']:
    for m in ['eager', 'graph']:
        b = J(f'bench_{arm}_{m}.json')
        L.append(f'| engine93hq {arm} {m} | ' + (f'{b["tok_s"]:.1f} | {b["peak_gib"]:.2f} | {b["layout_gib"]:.2f} | {b["peak_minus_layout_gib"]:.2f} | {b["graph"]["captured"]} cap / {b["graph"]["replays"]} replays |' if b else 'pending | | | | |'))
b = J('bench_hp_kv2p_eager.json'); L.append(f'| engine93hp kv2p eager | {b["tok_s"]:.1f} | {b["peak_gib"]:.2f} | | | |')
b = J('bench93h_n1024.json'); L.append(f'| hybrid90 HF path (kv2 + PACE48, fake) | {b["hf"]["tok_s"]:.1f} | {b["hf"]["peak_gib"]:.2f} | | | |')
L.append(f'| hyb93b engine (kv2 + PACE48) | {b["engine"]["tok_s"]:.1f} | {b["engine"]["peak_gib"]:.2f} | | | |')
open(f'{O}/verdict_table.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
