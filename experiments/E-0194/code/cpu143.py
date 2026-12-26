"""cpu143.py (container, CPU; via E-0190/logs/dev/run.sh): kl143.py without a GPU: (1) its arithmetic (kl143.py cpu143); (2) glue: joint138.glue's stub engine (model, prefill, layer steps, br185's loop, attention kernels as torch twins; real: Row, arenas, window, packing, checks) runs specs s143o, s143r and s143p
through kl143's install, measure and finish with made-up logits: reference saved, read back against itself = 0, positions, KV stored exactly, codec writes; (3) the mask of the mean law: rows outside it unchanged, rows inside = lin191.law.   usage: cpu143.py | cpu143.py glue SPEC OUTDIR (one process a spec)"""
import os,sys,json,subprocess,tempfile
D0=os.path.dirname(os.path.abspath(__file__));SD='/SSD/actquant_rloop/E-0191/specs/'
def glue(n,tmp):
    d=json.load(open(SD+n+'.json'));d['ref']={k:os.path.join(tmp,os.path.basename(f)) for k,f in d.get('ref',{}).items() if k=='O'};d['rows']=[dict(x,hist=x['hist'][:700-len(x['prompt_ids'])+1],t_b=700-len(x['prompt_ids'])+1,n_end=700-len(x['prompt_ids'])+1) for x in d['rows']];s=os.path.join(tmp,n+'.json');json.dump(d,open(s,'w'))
    os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp'],E190_LAM='32',E190_EPS='0.2');sys.argv=['kl143.py','--spec',s];sys.path.insert(0,D0)
    import torch,numpy as np,kl143 as K;V=K.V;V.CPUT=True;g=torch.Generator().manual_seed(1);base=torch.randn(2,4096,600,generator=g)*4;pert=torch.randn(4096,600,generator=g)
    m0=K.measure
    def measure(lg,live,p):
        x=torch.zeros(lg.shape[0],600);K.T.nx%=600
        for r,q in zip(live,p): x[r]=base[r//K.M,q]+(.5*pert[q] if K.AR[r%K.M]=='P' else 0)+(.2*pert[q].flip(0) if K.W=='w4' else 0)
        m0(x,live,p)
    K.measure=measure;K.weights=lambda:None;out=os.path.join(tmp,n+'.jsonl')
    class Done(Exception): pass
    def main(): sys.argv=[a for a in sys.argv if a!='--out'][:3]+['--out',out];K.main();raise Done
    V.main=main
    try: V.glue()
    except Done: pass
    z=np.load(out+'.kl143.npz');print('[cpu]',n,'glue passed; KL x 1,000',{k:np.round(1000*np.nanmean(z[k],(0,2)),4).tolist() for k in z.files if k[:3]=='kl_'})
    if n=='s143r': assert np.nanmax(np.abs(z['kl_O']))==0;print('[cpu] the saved reference read back by the same logits: 0 exactly')
def law():
    os.environ['E191_LIN']='H0c';sys.path[:0]=['/SSD/actquant_rloop/work/rloop/experiments/E-0191/code','/SSD/actquant_rloop/work/rloop/experiments/E-0190/code'];import torch,lin191 as L;g=torch.Generator().manual_seed(0);r=lambda *s:torch.randn(*s,generator=g);n=4;k=r(n,128);k=k/k.norm(dim=1,keepdim=True);a=[r(n,128,128),r(n,128,128),r(n,8,128),r(n,8,128),k,r(n).sigmoid(),r(n).sigmoid(),r(n,128),-.05*torch.ones(n),-.1*torch.ones(n),-.1*torch.ones(n)];f=lambda on:(lambda b:(L.law(*b,on),b)[1])([x.clone() for x in a]);x,y=f(torch.ones(n)),f(torch.tensor([0.,1,0,1]))
    assert torch.equal(y[1][::2],a[1][::2]) and torch.equal(y[1][1::2],x[1][1::2]) and not torch.equal(x[1][0],a[1][0]);print('[cpu] law: rows outside the mask unchanged bit for bit, rows inside as lin191.law')
if __name__=='__main__':
    if sys.argv[1:2]==['glue']: glue(*sys.argv[2:])
    elif sys.argv[1:]==['law']: law()
    else:
        t=tempfile.mkdtemp();py=[sys.executable,'-u'];subprocess.check_call(py+[os.path.join(D0,'kl143.py'),'cpu143']);env=dict(os.environ,PYTHONPATH='/SSD/actquant_rloop/work/rloop/experiments/E-0191/code:/SSD/actquant_rloop/work/rloop/experiments/E-0190/code:'+os.environ.get('PYTHONPATH',''))
        subprocess.check_call(py+[os.path.abspath(__file__),'law'],env=env)
        for n in('s143o','s143r','s143p'): subprocess.check_call(py+[os.path.abspath(__file__),'glue',n,t],env=env)
        print('[cpu143] ALL PASS')
