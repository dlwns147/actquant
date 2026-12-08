import glob,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m='Qwen3-8B'; KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0]; S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
fp=load(glob.glob(f'save/awq_table/*_{m}_axis_impact')[0],H,L,0)
B=['4.548','4.750','4.953','5.155','5.357','5.559','5.762','5.964','6.165','6.368']
print('knap - ours per family split by the item FP16 score: hi = FP16 >= 50 (FP16 right-ish), lo = FP16 < 50; values = sum over items / n items, per task averaged')
for i in [1,2,3,6]:
    s=load(S0P,H,L,i); k=load(KN,H,L,2*i+1); out=[]
    for f,ts in FAM.items():
        hi=[];lo=[]
        for t in ts:
            ks=set(s[t])&set(k[t])&set(fp[t]); n=len(ks)
            hi.append(sum(k[t][x]-s[t][x] for x in ks if fp[t][x]>=50)/n); lo.append(sum(k[t][x]-s[t][x] for x in ks if fp[t][x]<50)/n)
        out.append(f'{f[:6]} keep {np.mean(hi):+5.2f} beyond {np.mean(lo):+5.2f}')
    print(B[i],' | '.join(out))
