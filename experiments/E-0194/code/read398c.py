"""read398.py room | all (host): reading of mk398.py and mk398b.py (arm K5), repaired 2027-01-01 10:0x before any output was read (p191): the engine writes 'tokens', the gate 'gen'; U also cut at each rival's reach. ROOM IN TWO PARTS: full U - best rival >= 3 as frozen, for G2; U cut at P5's reach - P5 >= 1.9, for F5 and K5, which share P5's reach; line form widened (read392b.form); U = step 322's gate"""
import json,sys,numpy as np,tokenizers,mk318c as S,grade269 as G,read392b as R
T=tokenizers.Tokenizer.from_file('/data-store1/leesangjun/SSD/huggingface/tiiuae/Falcon-H1R-7B/tokenizer.json');X=json.load(open(R.D+'E-0191/specs/an398_P5.json'))['rows'];ids=[x['id'] for x in X];I=[S.gen(int(i.split('|')[1])) for i in ids];n=len(ids);RE={a:json.load(open(R.D+f'E-0191/specs/an398_{a}.json'))['rows'][0]['plan']['reach'] for a in('P4','P5','P6','P8')};W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);Y={}
for a in ['U','U4','U5','U6','U8','P4','P5','P6','P8']+(['G2','F5','K5'] if sys.argv[1]=='all' else []):
    o={};
    for l in open(R.D+('E-0194/b/gate322_h1r7.jsonl' if a[0]=='U' else f'E-0194/b/an398_{a}.jsonl')): r=json.loads(l);r['gen']=r['gen'] if 'gen' in r else r['tokens'];o[r.get('rid') or r.get('id')]=r
    Y[a]=np.stack([G.one(*g,R.form(T.decode(o[i]['gen'][:14336 if a=='U' else RE['P'+a[1]] if a[0]=='U' else 14336]))) for g,i in zip(I,ids)]);r=Y[a][:,:,4]>0
    print(a,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'recall slips a 100 written %.2f'%(100*((Y[a][:,:,0]>0)&(Y[a][:,:,3]==0)).sum()/(Y[a][:,:,3]==0).sum()),'tokens',int(np.mean([len(o[i]['gen']) for i in ids])))
m=lambda a:100*(Y[a][:,:,4]>0).mean(1);f=lambda d,q=2.5:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d/n,(q,100-q)))
def both(a,b): k=(Y[a][:,:,3]==0)&(Y[b][:,:,3]==0);return np.array([100*((Y[a][i,k[i],4]>0).mean()-(Y[b][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(n)])
B=max(('P4','P5','P6','P8'),key=lambda a:m(a).mean());print('ROOM: U -',B,f(m('U')-m(B)));[print('ROOM inside the reach',RE['P'+k],': U cut -','P'+k,f(m('U'+k)-m('P'+k)),'| both wrote',f(both('U'+k,'P'+k))) for k in '4568']
if sys.argv[1]=='all':
    print('DELAY F5 - K5',f(m('F5')-m('K5')),'| both wrote',f(both('F5','K5')));print('CHOICE K5 - P5',f(m('K5')-m('P5')),'| both wrote',f(both('K5','P5')));print('SUM F5 - P5',f(m('F5')-m('P5')),'| both wrote',f(both('F5','P5')));print('G2 - F5',f(m('G2')-m('F5')))
    for b in('P4','P5','P6','P8'): print('METHOD G2 -',b,f(m('G2')-m(b),.625),'(98.75 %) | both wrote',f(both('G2',b),.625))
