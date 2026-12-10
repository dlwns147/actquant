"""E-0093 step 12: pass / fail of an accept93sp3 summary (smoke gate of lane93sp3.sh). Expected values and tolerances:
 storage masks fake == packed (all), stored K / V max |diff| == 0 (tolerance 0; the exact fraction is a float32 mean over up to ~3M values and can print 0.99999994), pruned channels zero in both, codes vs the sp2
 layout equal (all), short prompts pruned in >= 1 layer-prompt, measured bytes == kvlayout (exact), sp3 / formula <= 1.01,
 B1 vs every other B bitwise, no NaN. Logit gap: reported, not gated (step 11 smoke: max 0.69-1.50).
  python check93sp3.py <summary.json>  -> markdown lines on stdout; exit 0 pass / 1 fail"""
import json, sys
d = json.load(open(sys.argv[1])); s = d['storage']['summary']; mb = d['kv_bytes']; rows = []
def chk(name, exp, act, ok): rows.append((name, exp, act, ok))
chk('masks fake == packed', 'True', s['masks_equal'], s['masks_equal'] is True)
chk('masks == old rule (prompts > R)', 'True', s['masks_equal_old_rule_long'], s['masks_equal_old_rule_long'] is True)
chk('K stored max |packed - fake| (exact fraction min, float32 mean)', '0.0 (tol 0)', (s['k_maxabs'], s['k_exact_min']), s['k_maxabs'] == 0.0)
chk('V stored max |packed - fake| (exact fraction min, float32 mean)', '0.0 (tol 0)', (s['v_maxabs'], s['v_exact_min']), s['v_maxabs'] == 0.0)
chk('short-prompt K / V exact min', '1.0 / 1.0', (s['short_k_exact_min'], s['short_v_exact_min']), s['short_k_exact_min'] == 1.0 and s['short_v_exact_min'] == 1.0)
chk('short-prompt layer-prompts pruned', '> 0', s['short_rows_pruned'], s['short_rows_pruned'] > 0)
chk('pruned channels zero in both', 'True', s['pruned_zero_both'], s['pruned_zero_both'] is True)
chk('codes vs sp2 10-per-word layout', 'all equal', f"{s['codes_vs_sp2_all_equal']} ({s['codes_vs_sp2_layer_prompts']} layer-prompts, K3 {s['codes_vs_sp2_k3_layer_prompts']}, V3 {s['codes_vs_sp2_v3_layer_prompts']})", s['codes_vs_sp2_all_equal'] is True)
chk('measured B/token == kvlayout sp3', 'exact', f"{mb['per_token']} vs {mb['kvlayout_sp3']}", mb['exact_sp3'] is True)
chk('measured sp2 B/token == kvlayout sp2', 'exact', f"{mb['sp2_per_token_measured']} vs {mb['kvlayout_sp2']}", mb['exact_sp2'] is True)
chk('sp3 / formula', '<= 1.01', round(mb['ratio_sp3_over_formula'], 5), mb['ratio_sp3_over_formula'] <= 1.01)
for k, v in d['cmp'].items(): chk(k + ' bitwise', 'True', v['all_bitwise'], v['all_bitwise'] is True)
nan = sum(x['packed_nan_steps'] + x['fake_nan_steps'] for x in d['packed_vs_fake']); chk('NaN steps', '0', nan, nan == 0)
ok = all(r[3] for r in rows)
print(f"### check93sp3 {d['cfg']} ntok {d['ntok']}: {'PASS' if ok else 'FAIL'}\n| check | expected | actual | ok |\n|---|---|---|---|")
for r in rows: print(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} |')
print('\n| test | prompt len | max gap | gap before row 128 | gap from row 128 | median | argmax agree | disagree (fake margin) |\n|---|---|---|---|---|---|---|---|')
for x in d['packed_vs_fake']:
    print(f"| {x['test']} | {x['prompt_len']} | {x['max_logit_gap']:.3f} | {x['max_gap_before_row_128']} | {x['max_gap_from_row_128']} | {x['median_logit_gap']:.3f} | {x['argmax_agree']:.4f} | {x['n_disagree']} ({x['fake_margin_at_disagree'][:5]}) |")
sys.exit(0 if ok else 1)
