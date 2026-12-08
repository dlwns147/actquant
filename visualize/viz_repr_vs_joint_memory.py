"""Memory-axis strided-JSD comparison per n_token, both HQQ measured JSD:
  * representative = the 12 per-axis-argmin archs (post_search_wkv 260706), each with
    its MEASURED joint JSD and n_token-dependent memory (exact deployed arch dict).
  * 2nd-stage joint search = 2607050141 archive (10500 archs), memory per n_token.
Frontier = best (min) JSD achievable at <= memory. On the MEMORY budget the 2nd
search is free to re-split W/KV, unlike the representative's fixed 3x4 (w,kv) grid.
Output: repr_vs_joint_memory.png
"""
import os, re, glob, json, ast
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
CFG=json.load(open(os.path.join(ROOT,'config/llama.json')))['Llama-3.1-8B-Instruct']; THINK=32
NT=[16384,32768,65536,131072]

def cmem(arch,nt,wgs=128,R=128,think=THINK,sink=8):
    wm=0
    for L in CFG['linear']:
        od,ind=map(int,CFG['linear_shape'][L]); lgs=ind if wgs==-1 else wgs
        for b in arch['q']['w'][L]:
            wm+=od*ind*b//8
            if b<16: wm+=(ind//lgs)*od*4
    wm+=int(CFG['vocab_size'])*int(CFG['hidden_size'])*4+int(CFG['n_norm'])*int(CFG['hidden_size'])*2+int(CFG['max_position_embeddings'])*int(CFG['head_dim'])*2
    hd=int(CFG['head_dim']); p=arch.get('p',{}); cm=0
    for tg in ['k','v']:
        kvd=int(CFG['linear_shape'][CFG[f'{tg}_linear']][0]); nh=kvd//hd
        for (b,gs),pd in zip(arch['q'][tg],p.get(tg,[0]*len(arch['q'][tg]))):
            n=int(nt); r=min(R,n); s=min(sink,n); t=min(think,n) if pd>0 else n
            c={('fp','full'):0,('fp','pru'):0,('q','full'):0,('q','pru'):0}
            for a,bb in zip(sorted({0,s,n-r,n-t,n}),sorted({0,s,n-r,n-t,n})[1:]):
                if bb<=a: continue
                c[('fp' if (a<s or a>=n-r) else 'q','full' if (a<s or a>=n-t) else 'pru')]+=bb-a
            fd=nh*hd; prd=nh*(hd-pd)
            def qm(d):
                m=d*b/8
                return m+((d/gs)*4 if b<16 else 0)
            cm+=c[('fp','full')]*fd*2+c[('fp','pru')]*prd*2+c[('q','full')]*qm(fd)+c[('q','pru')]*qm(prd)
    return wm+cm

reps=[]
for f in sorted(glob.glob('/home1/leesangjun/out/actquant/post_search_wkv/260706/*.out')):
    t=open(f,errors='ignore').read()
    cmn=re.search(r"comp_obj_min=\[([\d.]+), ([\d.]+)\]",t); loss=re.search(r"\[0\] loss: \[([\d.]+)\]",t); am=re.search(r"^arch: (\{.*\})$",t,re.M)
    if cmn and loss and am:
        reps.append(dict(w=float(cmn.group(1))+0.005,kv=float(cmn.group(2))+0.005,jsd=float(loss.group(1)),arch=ast.literal_eval(am.group(1))))
ss=json.load(open(os.path.join(ROOT,'save/second_search/2607050141_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0.3_dk200_st128_pp512_sk8_s0/iter_200.stats')))['archive']
ssarch=[x[0] for x in ss]; ssJ=np.array([x[1] for x in ss])

def frontier(mem,jsd,grid):
    o=np.argsort(mem); ms=mem[o]; js=np.minimum.accumulate(jsd[o]); out=np.full(len(grid),np.nan)
    for i,g in enumerate(grid):
        k=np.searchsorted(ms,g,side='right')-1
        if k>=0: out[i]=js[k]
    return out

fig,axes=plt.subplots(2,2,figsize=(15,11)); axes=axes.ravel()
summary=[]
for ax,nt in zip(axes,NT):
    memr=np.array([cmem(r['arch'],nt) for r in reps]); jr=np.array([r['jsd'] for r in reps])
    m2=np.array([cmem(a,nt) for a in ssarch])
    lo,hi=memr.min(),memr.max(); grid=np.linspace(lo,hi,60)
    fr=frontier(memr,jr,grid); f2=frontier(m2,ssJ,grid)
    ax.scatter(m2/1e9,ssJ,s=5,alpha=.10,color='tab:orange')
    ax.plot(grid/1e9,f2,'-',color='tab:orange',lw=2.4,label='2nd-stage joint search — best JSD @<=mem')
    ax.plot(grid/1e9,fr,'-',color='tab:blue',lw=2.4,label='representative per-axis-argmin — best JSD @<=mem')
    ax.scatter(memr/1e9,jr,marker='*',s=170,color='tab:blue',edgecolor='k',lw=.5,zorder=5,label='representative 12 archs (measured)')
    for r,mm in zip(reps,memr):
        ax.annotate(f"{r['w']:.1f}/{r['kv']:.2f}",(mm/1e9,r['jsd']),fontsize=5.5,ha='left',va='bottom',color='navy')
    gap=fr-f2; mg=np.nanmean(gap); summary.append((nt,mg))
    ax.set_title(f'n_token={nt}  |  mean frontier gap (rep-2nd) = {mg:+.4f}  '
                 f'({"2nd better" if mg>0.002 else ("rep better" if mg<-0.002 else "tie")})')
    ax.set_xlabel('total memory (GB)'); ax.set_ylabel('measured strided JSD'); ax.set_yscale('log')
    ax.set_xlim((lo-0.1e9)/1e9,(hi+0.1e9)/1e9); ax.set_ylim(0.015,0.3); ax.grid(alpha=.3)
    if nt==NT[0]: ax.legend(fontsize=8)
fig.suptitle('Memory-budget strided-JSD frontier per n_token: representative per-axis-argmin vs 2nd-stage joint search (both HQQ measured)',fontsize=12)
fig.tight_layout(rect=[0,0,1,0.97])
o=os.path.join(HERE,'repr_vs_joint_memory.png'); fig.savefig(o,dpi=130); print('wrote',o)
print("\n n_token | mean frontier gap (rep - 2nd) | winner")
for nt,mg in summary:
    print(f"  {nt:6d} | {mg:+.4f} | {'2nd better' if mg>0.002 else ('rep better' if mg<-0.002 else 'tie')}")
