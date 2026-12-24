"""lin194k.py (step 37): rival of 2611.40077, every state head's decay g -> g^K (K = env E194_K, 2 in the paper) at every generated token, exact state; the prompt is read with the original decay (their checkpoint edit covers it too; keeping or losing the prompt's part changed nothing in step 29). gc is log g, so gc * K"""
import os,sys,torch
sys.path.insert(0,'/SSD/actquant_rloop/work/rloop/experiments/E-0190/code');import br190 as BN
K=float(os.environ['E194_K']);s0=BN.ls126.step_ls;C={}
def step_k(GS,s,j,qc,kc,vc,gc,bc,*a):
    if j not in C: C[j]=(float(gc.float().max()),float(gc.float().min()))
    return s0(GS,s,j,qc,kc,vc,gc*K,bc,*a)
if __name__=='__main__':
    BN.ls126.step_ls=step_k;BN.main();print(f'[lin194k] decay to the power {K}; layers {len(C)}; largest log decay seen {max(x[0] for x in C.values()):.4g} (must be <= 0), smallest {min(x[1] for x in C.values()):.4g}',flush=True);assert len(C)==24 and max(x[0] for x in C.values())<=1e-3
