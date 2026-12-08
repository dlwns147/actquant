"""WHY MCKP collapses at the 131072 right-end (high-memory) budgets — a mechanism
figure. At long context, KV cache dominates memory, so a high memory budget can be
spent two ways: (A) push eff_kvbits to the max (expensive KV, tiny loss benefit) with
starved low-bit weights, or (B) balance high weight-bits with moderate KV. MCKP's
DP-marginal front only offers (A) in the top memory band → its picked arch is
KV-saturated / weight-starved (3-bit weights dominate JSD), so loss JUMPS UP even
though memory went UP. The two-stage archive has the balanced (B) archs and stays low.

Panels (fig/06_mckp_rightend_collapse.png):
  A  picked-arch bit allocation (wbits & eff_kvbits) vs budget @128K — MCKP's wbits crashes
  B  the collapse band (9.37 GB ±0.5%): every arch in (wbits, eff_kvbits), MCKP vs second
  C  memory split (weight vs KV) of the picked arch: MCKP good vs MCKP spike vs second
  D  loss vs budget @128K right end — MCKP measured jumps; second stays low
"""
import os, json, csv
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, 'fig'); os.makedirs(FIG, exist_ok=True)
SECOND = os.path.join(ROOT, 'save/second_search/2607070153_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0_dk0_st128_pp512_sk8_s0/iter_200.stats')
MCKP   = os.path.join(ROOT, 'save/search/mckp/2607111547_Llama-3.1-8B-Instruct_wbits-eff_kvbits_loss_w_hqq_kv_kivi-think_w234kv234bits_128res_sk8_obj_2-1_5-5_jsd_wikitext2_128sample_2048seq_128stride_pp512/iter_mckp.stats')
MCKP_CSV = '/home1/leesangjun/out/actquant/post_search/260712/hqq_loss/results.csv'
CFG = json.load(open(os.path.join(ROOT, 'config/llama.json')))['Llama-3.1-8B-Instruct']
W_GS = 128; HEAD = int(CFG['head_dim']); T = 131072; TH = 0.005
C_SEC, C_MCKP = '#1f77b4', '#2ca02c'
def _lin(mn, mx, b=12): return [mn + ((mx-mn)*i + (b-1)//2)//(b-1) for i in range(b)]
BUD = _lin(6378496000, 9664471040)

def _wmem(a):
    wm = 0
    for lin in CFG['linear']:
        o, i = map(int, CFG['linear_shape'][lin])
        for b in a['q']['w'][lin]:
            wm += o*i*b//8
            if b < 16: wm += (i//W_GS)*o*4
    return wm + int(CFG['vocab_size'])*int(CFG['hidden_size'])*4 + int(CFG['n_norm'])*int(CFG['hidden_size'])*2 + int(CFG['max_position_embeddings'])*HEAD*2
def _fs(a):
    F = Sl = 0.0; p = a.get('p', {})
    for t in ['k', 'v']:
        nh = int(CFG['linear_shape'][CFG[f'{t}_linear']][0])//HEAD
        for (b, gs), pr in zip(a['q'][t], p.get(t, [0]*len(a['q'][t]))):
            full = nh*HEAD; pru = nh*(HEAD-pr)
            qm = lambda d: d*b/8 + ((d/gs)*4 if b < 16 else 0)
            if pr > 0: F += 40*full*2 + 96*pru*2; Sl += qm(pru)
            else:      F += 136*full*2;           Sl += qm(full)
    return F, Sl
def load(p):
    arc = json.load(open(p))['archive']; A = [x[0] for x in arc]
    fs = np.array([_fs(a) for a in A])
    return dict(J=np.array([x[1] for x in arc], float), WB=np.array([x[2] for x in arc], float),
                EK=np.array([x[3] for x in arc], float), W=np.array([_wmem(a) for a in A], float),
                FPC=fs[:, 0], SLOPE=fs[:, 1])
S = load(SECOND); M = load(MCKP)
def mem(d): return d['W'] + d['FPC'] + d['SLOPE']*(T-136)
mS = mem(S); mM = mem(M)

# MCKP measured (results.csv) for 128K
mck_meas = []
for row in csv.reader(open(MCKP_CSV)):
    if not row or row[0] == 'filename' or len(row) < 15: continue
    try:
        if int(row[12]) == T: mck_meas.append((float(row[11]), float(row[14])))
    except ValueError: pass
mck_meas = np.array(sorted(mck_meas))

def pick(d, m, V, by='J'):
    idx = np.where((m >= V*(1-TH)) & (m <= V*(1+TH)))[0]
    if not len(idx): return None
    return idx[np.argmin(d[by][idx])]

fig = plt.figure(figsize=(16.5, 11.5))
gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.22)

# ---- A: picked-arch bit allocation vs budget ----
axA = fig.add_subplot(gs[0, 0])
xs = np.array(BUD)/1e9
wM = []; eM = []; wS = []; eS = []
for V in BUD:
    im = pick(M, mM, V); iss = pick(S, mS, V)
    wM.append(M['WB'][im] if im is not None else np.nan); eM.append(M['EK'][im] if im is not None else np.nan)
    wS.append(S['WB'][iss] if iss is not None else np.nan); eS.append(S['EK'][iss] if iss is not None else np.nan)
axA.plot(xs, wM, '-s', color=C_MCKP, lw=2.2, ms=5, label='MCKP  weight-bits')
axA.plot(xs, eM, '--s', color=C_MCKP, lw=1.8, ms=4, mfc='white', label='MCKP  KV-bits (eff)')
axA.plot(xs, wS, '-o', color=C_SEC, lw=2.2, ms=5, label='ours  weight-bits')
axA.plot(xs, eS, '--o', color=C_SEC, lw=1.8, ms=4, mfc='white', label='ours  KV-bits (eff)')
axA.axhline(4.25, color='gray', ls=':', lw=1); axA.text(xs[0], 4.28, 'KV max (4.25)', fontsize=8, color='gray')
axA.annotate('MCKP dumps budget into KV (saturates 4.25)\nand STARVES weights to ~3-bit → loss explodes',
             xy=(xs[-2], wM[-2]), xytext=(xs[3], 2.55), fontsize=8.5, color=C_MCKP,
             arrowprops=dict(arrowstyle='->', color=C_MCKP, lw=1.1))
axA.set_xlabel('Memory budget (GB)'); axA.set_ylabel('bits of the SELECTED arch')
axA.set_title('(A) What the picked arch spends its bits on @128K\nMCKP crashes weight-bits at the right end; ours stays balanced',
              fontsize=11, weight='semibold')
axA.legend(fontsize=8, ncol=2, loc='lower right'); axA.grid(alpha=.3); axA.set_ylim(2.2, 4.5)

# ---- B: the collapse band contents in (wbits, eff_kvbits) ----
axB = fig.add_subplot(gs[0, 1])
Vc = BUD[10]                                   # ~9.37 GB collapse budget
bM = np.where((mM >= Vc*(1-TH)) & (mM <= Vc*(1+TH)))[0]
bS = np.where((mS >= Vc*(1-TH)) & (mS <= Vc*(1+TH)))[0]
axB.scatter(S['WB'][bS], S['EK'][bS], s=30, c=C_SEC, alpha=.5, label=f'ours archs in band ({len(bS)})')
axB.scatter(M['WB'][bM], M['EK'][bM], s=45, c=C_MCKP, marker='s', alpha=.75, label=f'MCKP archs in band ({len(bM)})')
# mark the picked (min-loss) arch of each
iMp = bM[np.argmin(M['J'][bM])]; iSp = bS[np.argmin(S['J'][bS])]
axB.scatter(M['WB'][iMp], M['EK'][iMp], s=240, facecolors='none', edgecolors=C_MCKP, lw=2.2, zorder=5)
axB.scatter(S['WB'][iSp], S['EK'][iSp], s=240, facecolors='none', edgecolors=C_SEC, lw=2.2, zorder=5)
axB.annotate('MCKP picks here:\nKV maxed, weights ~3-bit', (M['WB'][iMp], M['EK'][iMp]),
             xytext=(3.35, 4.02), fontsize=8.5, color=C_MCKP, arrowprops=dict(arrowstyle='->', color=C_MCKP))
axB.annotate('ours picks here:\nbalanced (hi-W, mid-KV)', (S['WB'][iSp], S['EK'][iSp]),
             xytext=(3.5, 3.15), fontsize=8.5, color=C_SEC, arrowprops=dict(arrowstyle='->', color=C_SEC))
axB.add_patch(plt.Rectangle((3.7, 3.2), 0.55, 0.5, fill=False, ls='--', ec='k', lw=1.2))
axB.text(3.72, 3.02, 'balanced region MCKP\'s front never covers', fontsize=8, color='k')
axB.set_xlabel('weight-bits (wbits)'); axB.set_ylabel('KV-bits (eff_kvbits)')
axB.set_title(f'(B) Every arch in the collapse band ({Vc/1e9:.2f} GB ±0.5%) @128K\n'
              f'MCKP has ONLY KV-saturated points; ours has balanced ones', fontsize=11, weight='semibold')
axB.legend(fontsize=8.5, loc='lower left'); axB.grid(alpha=.3)

# ---- C: memory split (weight vs KV) of the picked arch ----
axC = fig.add_subplot(gs[1, 0])
def split(d, idx):
    return d['W'][idx]/1e9, (d['FPC'][idx] + d['SLOPE'][idx]*(T-136))/1e9
def mckp_measured_at(V):   # real measured JSD from results.csv, nearest memory
    return mck_meas[np.argmin(np.abs(mck_meas[:, 0]-V)), 1]
cases = []
igood = pick(M, mM, BUD[9]); ispk = pick(M, mM, BUD[10]); isec = pick(S, mS, BUD[10])
for lab, d, idx, jval in [(f'MCKP\n@{BUD[9]/1e9:.2f}GB\n(still ok)', M, igood, mckp_measured_at(BUD[9])),
                          (f'MCKP\n@{BUD[10]/1e9:.2f}GB\n(COLLAPSE)', M, ispk, mckp_measured_at(BUD[10])),
                          (f'ours\n@{BUD[10]/1e9:.2f}GB', S, isec, S['J'][isec])]:
    w, kv = split(d, idx)
    cases.append((lab, w, kv, d['WB'][idx], d['EK'][idx], jval))
x = np.arange(len(cases))
wv = [c[1] for c in cases]; kvv = [c[2] for c in cases]
axC.bar(x, wv, 0.55, color='#8c8c8c', label='weight memory')
axC.bar(x, kvv, 0.55, bottom=wv, color='#f4a582', label='KV-cache memory')
for i, c in enumerate(cases):
    axC.text(i, c[1]/2, f'W={c[3]:.2f}b', ha='center', fontsize=8.5, color='white', weight='bold')
    axC.text(i, c[1]+c[2]/2, f'KV eff={c[4]:.2f}b', ha='center', fontsize=8.5, color='#5a2a10')
    axC.text(i, c[1]+c[2]+0.12, f'JSD {c[5]:.3f}', ha='center', fontsize=9, weight='bold',
             color=(C_MCKP if 'MCKP' in c[0] else C_SEC))
axC.set_xticks(x); axC.set_xticklabels([c[0] for c in cases], fontsize=8.5)
axC.set_ylabel('memory (GB)'); axC.set_title('(C) Where the memory goes in the picked arch\n'
              'MCKP\'s extra 0.3 GB all → KV; weights drop 4.2→3.1-bit → JSD 5× worse',
              fontsize=11, weight='semibold')
axC.legend(fontsize=9, loc='upper left'); axC.grid(alpha=.3, axis='y')

# ---- D: loss vs budget @128K right end ----
axD = fig.add_subplot(gs[1, 1])
ys = np.array([S['J'][pick(S, mS, V)] if pick(S, mS, V) is not None else np.nan for V in BUD])
axD.plot(xs, ys, '-o', color=C_SEC, lw=2.4, ms=5, label='ours (measured)')
axD.plot(mck_meas[:, 0]/1e9, mck_meas[:, 1], '-s', color=C_MCKP, lw=2.4, ms=6, label='MCKP (measured)')
axD.set_yscale('log'); axD.set_xlim(8.3, 9.8)
sp = np.argmax(mck_meas[:, 1] > 3*np.interp(mck_meas[:, 0]/1e9, xs, ys))
bx, by = mck_meas[sp]
axD.annotate(f'more memory, WORSE loss:\n{by:.3f} vs ours {np.interp(bx/1e9, xs, ys):.3f}',
             xy=(bx/1e9, by), xytext=(8.5, by*0.6), fontsize=9, color=C_MCKP,
             arrowprops=dict(arrowstyle='->', color=C_MCKP, lw=1.2))
axD.set_xlabel('Memory budget (GB)'); axD.set_ylabel('measured strided JSD (log) — LOWER better')
axD.set_title('(D) The symptom: MCKP loss spikes UP at the right end\n(non-monotone — the tell-tale of a front gap)',
              fontsize=11, weight='semibold')
axD.legend(fontsize=9, loc='lower left'); axD.grid(alpha=.3, which='both')

fig.suptitle('Why MCKP collapses at the 131072 (128K) high-memory right end — a coverage gap in its DP-marginal front  '
             '(Llama-3.1-8B-Instruct)', fontsize=13, weight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.96])
o = os.path.join(FIG, '06_mckp_rightend_collapse.png'); fig.savefig(o, dpi=140); print('wrote', o)
print(f'collapse budget {Vc/1e9:.3f}GB: MCKP band {len(bM)} archs (wbits {M["WB"][bM].min():.2f}-{M["WB"][bM].max():.2f}, '
      f'eff {M["EK"][bM].min():.2f}-{M["EK"][bM].max():.2f}) vs ours {len(bS)} archs '
      f'(wbits {S["WB"][bS].min():.2f}-{S["WB"][bS].max():.2f}, eff {S["EK"][bS].min():.2f}-{S["EK"][bS].max():.2f})')
