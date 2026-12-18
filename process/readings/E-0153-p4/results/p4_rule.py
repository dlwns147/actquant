"""p4: write results/p4_rule.json (the common-cell rule for rwe1) with a sha256 of its body. Reads results/p4_ana.json, results/p4_sim_*.json, the lock."""
import sys; sys.path.insert(0,'code')
from p4_common import *
d=build(); a=json.load(open('results/p4_ana.json')); sa=json.load(open('results/p4_sim_all.json')); sn=json.load(open('results/p4_sim_noeq8.json'))
U=d.U21; pairs=[p for p in d.pairs if p[0] in U and p[1] in U]
def first80(R):
    ok=[r for r in R if r['det']>=0.8]; return min(ok,key=lambda r:r['gain']) if ok else None
f=first80(sa['R']); eq8=a['riv_common_all']['Eq8_2K']
rule=dict(name='p4 common-cell rule for the rwe1 retrodiction',lock_sha256=d.sha,
 plans=sorted(U),plan_names=sorted(d.name[p] for p in U),excluded_plans={'A7k3':'shares cells only with G7k3 (no common cells with the other 21)'},
 cells='the 480 (item, seed) cells held by all 21 plans = 120 items x 4 seeds',cells_sha256=hashlib.sha256(json.dumps(d.C21).encode()).hexdigest(),n_cells=len(d.C21),
 pairs=sorted(pairs),n_pairs=len(pairs),pairs_sha256=hashlib.sha256(json.dumps(sorted(pairs)).encode()).hexdigest(),
 difference='d_AB = 100 x mean over the 120 items of the item mean (over the 4 seeds) of acc_A - acc_B, on the 480 common cells; d_AB+d_BC+d_CA = 0 by algebra',
 metric='Spearman between the frozen score difference (score_A - score_B, sign so that higher = more accurate) and d_AB over the 210 pairs; plan bootstrap (resample plans, pair weight = product of multiplicities) for intervals',
 rival=dict(name='Eq. 8 2K',spearman=eq8,source='results/p1_scores.json eq8_2k'),
 detectable_gain=dict(grid_first_ge_80pct=f,interpolated_about=0.26,used=round(f['gain'],2),note='100 sims x 150 plan-bootstrap per alpha; detection rate +-0.04'),
 confirm_threshold_spearman=round(eq8+f['gain'],2),
 ceiling=dict(data_perfect_score=a['ceiling']['perfect_common'],split_half_held_out=a['ceiling']['split_common'],simulation=float(np.mean([r['ceil'] for r in sa['R']]))),
 retrodiction_use='confirm only if the frozen score reaches the threshold; a score at or below Eq. 8 2K is refuted; between them the archive does not decide. Plans built from Eq. 8 (11 of 21) favour Eq. 8 by construction.',
 without_eq8_built=dict(plans=sn['plans'],pairs=sn['pairs'],verdict='cannot confirm: even a perfect score is detected only %.2f of the time (gain %.2f); refute only'%(sn['R'][-1]['det'],sn['R'][-1]['gain'])),
 not_exported='no fitted score is exported as a candidate cost')
body=json.dumps(rule,sort_keys=True); rule['sha256_of_body_without_this_field']=hashlib.sha256(body.encode()).hexdigest()
json.dump(rule,open('results/p4_rule.json','w'),sort_keys=True,indent=1); print(rule['sha256_of_body_without_this_field'],rule['confirm_threshold_spearman'],sum(1 for p in U if d.eq8built(p)))
