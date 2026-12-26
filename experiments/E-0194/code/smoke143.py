"""smoke143.py [DIR]: step 143, reads s143{o,r,d,p,l}: PASS / FAIL lines. (1) the original against itself, two processes: 0; (2) parity of the two weight paths: W4 values loaded like the original's against the packed W4 of every plan run, exact state, same tokens: near 0; (3) the model that saved the reference is the one that wrote the texts:
its entropies against the record of 12-11, beside those of W4; (4) the E rows of two processes agree; (5) plan and law change something"""
import sys,os,json,numpy as np
A=next(p for p in('/SSD/actquant_rloop/','/data-store1/leesangjun/SSD/SJ/actquant_rloop/') if os.path.exists(p+'E-0194/b'));B=sys.argv[1] if len(sys.argv)>1 else A+'E-0194/b';Z={k:np.load(f'{B}/s143{k}.jsonl.kl143.npz') for k in 'ordpl'};bad=0
def say(ok,s):
    global bad
    bad+=not ok;print('[s143]',s,'PASS' if ok else 'FAIL')
m=lambda k,n,a:Z[k]['kl_'+n][:,Z[k]['arms'].tolist().index(a)];M=lambda x:float(np.nanmean(x));t=lambda x:f'{1000*M(x):.3e} (largest {1000*float(np.nanmax(np.abs(x))):.2e})'
x=m('r','O','E');say(abs(M(x))<1e-6,f'KL x 1,000 original || original, second process {t(x)}, exactly 0: {bool(np.nanmax(np.abs(x))==0)}')
x,y,w=m('p','D','E'),m('p','D','P'),m('p','O','E');say(abs(M(x))<1e-5 and abs(M(x))<.01*min(M(y),M(w)),f'parity of the paths: KL x 1,000 W4 loaded like the original || W4 packed {t(x)}, exactly 0: {bool(np.nanmax(np.abs(x))==0)}; for scale, to HX1017 {1000*M(y):.3f}, original || W4 {1000*M(w):.3f}')
R=[r['meta']['rec'] for r in json.load(open(A+'E-0191/specs/s143o.json'))['rows'] if r['meta'].get('rec')];p=Z['o']['plen']
def ent(k): e=Z[k]['ent'][:,0];return float(np.mean(np.concatenate([np.abs(e[i,p[i]:]-np.array(r[1:e.shape[1]-p[i]+1])) for i,r in enumerate(R)])))
u,v=ent('o'),ent('p');say(u<.5*v,f'entropy against the record of the run that wrote the texts, mean |difference|: original {u:.4f}, W4 {v:.4f}')
x=np.abs(m('p','O','E')-m('l','O','E'));say(M(x)<1e-6,f'E rows of the plan run and of the law run: mean |difference| of KL x 1,000 {1000*M(x):.2e}')
say(min(M(m('p','e','P')),M(m('l','e','L')))>1e-4,f'KL x 1,000 to W4 exact: HX1017 {1000*M(m("p","e","P")):.3f}, its law {1000*M(m("l","e","L")):.3f}; to the original: W4 exact {1000*M(w):.3f}, HX1017 {1000*M(m("p","O","P")):.3f}, law {1000*M(m("l","O","L")):.3f} (2 texts, no reading)')
print('[s143] another slot of the batch: KL x 1,000',{k:t(m(k,'e','E2')) for k in 'opl'});sys.exit(bad>0)
