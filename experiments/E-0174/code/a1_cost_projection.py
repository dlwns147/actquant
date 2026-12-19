"""E-0174 p1 Stage-0 cost projection for A1 forced replay (arithmetic only, no GPU).
Inputs (measured elsewhere): E-0172 DB7 rollout lengths (mean n_gen, 38 rows so far), E-0169 p1 chunk-path prefill timings
(path.md: 16,123 tok 6.75 s, 14,104 tok 5.83 s, 7,918 tok 2.90 s; batch 1, HF GDN fallback), DB7 bit histogram."""
import numpy as np, json
menu=[2,3,4,6,8]; db=np.load('experiments/E-0128/results/p52/bits_DB7.npy')
idx=np.array([menu.index(int(b)) for b in db])
nv=int(sum((i>0)+(i<4) for i in idx))                      # single-head moves b_h +-1 on the menu
R=256; Lmean=8047.0                                         # fit prompts x mean rollout length (E-0172 ctl DB7 rows)
tok_plan=R*Lmean                                            # forced tokens to replay ONE plan over all rollouts
rate={'measured_E0169_batch1':16123/6.75, 'measured_8k':7918/2.90}
out={'moves_per_iteration':nv,'rollouts':R,'mean_len':Lmean,'tokens_per_plan_replay':tok_plan,'fixed_text_tokens_per_fork_pass':4e8}
for name,r in list(rate.items())+[('optimistic_x4_batching',4*16123/6.75)]:
    for share,lab in ((1.0,'noshare'),(0.5,'layer_share_avg_half')):
        tot=nv*tok_plan*share                              # all variants, one iteration
        gh=tot/r/3600
        out[f'{name}|{lab}']=dict(tok_per_s=r,forced_tokens=tot,gpu_h_one_iter=gh,gpu_h_two_iters=2*gh)
# the fixed text's own figure: ~5.5 forks x ~400M tokens = 2.2G tokens per iteration at the measured rate
out['fixed_text_figure_2.2G_tok_per_iter_at_measured_rate_gpu_h']=2.2e9/rate['measured_E0169_batch1']/3600
out['threshold_gpu_h_two_iters']=18
json.dump(out,open('experiments/E-0174/results/probes/p1_cost_projection.json','w'),indent=1)
for k,v in out.items(): print(k,v)
