"""plans9b.py [OUTDIR BASE WIDTHS.json] (container, CPU): plan files of the 9B in the engine's form = q9/plans/U8.pt (its row weights from the 9B's calibration; pivots kept) with other widths: U8, F1 (price102.const reads its row weights), V178w{6,4,3,2} (one width in all heads), A2 (the 4B's widths: the driver wants the store, arm X puts no head in it), G79g4/5/6, G79t50/60 (wid9b.json). A file on disk is compared, never replaced"""
import sys,os,json,copy,torch,numpy as np
H=os.path.dirname(os.path.abspath(__file__));A='/SSD/actquant_rloop/E-0194/';o,b,w=sys.argv[1:4] if len(sys.argv)>3 else (A,A+'q9/plans/U8.pt',A+'wid9b.json');L=lambda f:torch.load(f,map_location='cpu',weights_only=False);T=L(b);K=sorted(T['plan'],key=int);assert len(K)==24
def bits(e): return np.concatenate([np.asarray(e['plan'][k][0]) for k in K]).astype(int)
assert (bits(T)==8).all();W=dict(U8=[8]*768,F1=[8]*768,A2=json.load(open(H+'/wid161.json'))['A2'],**{f'V178w{v}':[v]*768 for v in(6,4,3,2)});W.update(json.load(open(w)) if os.path.exists(w) else {})
for n,v in W.items():
    v=np.array(v);assert v.shape==(768,);e=copy.deepcopy(T);f=os.path.join(o,n+'.pt')
    for i,k in enumerate(K): q=e['plan'][k];e['plan'][k]=type(q)([torch.as_tensor(v[32*i:32*i+32]).to(q[0].dtype),*q[1:]])
    assert (bits(e)==v).all()
    if os.path.exists(f): z=L(f);assert (bits(z)==v).all() and all(torch.equal(torch.as_tensor(z['plan'][k][1]),torch.as_tensor(T['plan'][k][1])) for k in K),(f,'other widths or row weights')
    else: torch.save(e,f+f'.{os.getpid()}');os.replace(f+f'.{os.getpid()}',f)
print('[plans9b]',len(W),'plan files in',o,flush=True)
