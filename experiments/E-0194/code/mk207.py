"""mk207.py smoke | specs [abc] (host; numpy; step 207, arm V): specs beside arm X's, field by field the same but driver, k0, names, tables
  smoke   s207x  the 16 smoke texts of s179y (arm X's driver) with ITS tables written as (bits, K = 8), k0 = 8 everywhere: must give s179y's tokens and state (test207.py x8). No new constant needed
          s207v   the same texts, tables of plan207.solve, menu cells_all; caps lowered by what V's start is cheaper than X's, so as much goes down as in s179y. No row of it fills its memory (nor in s179y: from its start to all at the last step takes about 2,000 tokens); the N4 run does, and verify207.py checks those ends
  specs   q179{a,b,c}50V{0,1} from q179{a,b,c}50X{0,1}: same rows, seeds, caps, slots, order
Checks: every table by verify207.walk against solve's own bookkeeping (the last token held, never over the cap); X's tables in V's words = verify179.walk at every token where bytes change"""
import json,os,sys,plan207 as L,sched179 as S,verify179 as V9,verify207 as V7,mk179 as K9
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';rd=lambda n:json.load(open(f'{SP}{n}.json'))
def put(n,d):
    f=f'{SP}{n}.json';t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t,(f,'other content');open(f,'w').write(t);print(n,len(d['rows']),'rows',d['mf'],'slots',flush=True)
def x_in_v(tab):
    o=[]
    for n,e in tab: assert set(e)<={'m','l'};o.append([n,{**({'v':[[w,8,g] for w,g in e['m']]} if 'm' in e else {}),**({'l':e['l']} if 'l' in e else {})}])
    return o
def make(D,a,b,arm,k0,tab,**head):
    D.update(driver='joint207',k0=k0,**head);m=0;seen={}
    for x in D['rows']:
        assert x['rid'].count(a)==1;x['rid']=x['rid'].replace(a,b);y=x['meta'];y['arm']=y['arm'][:-1]+arm;p=len(x['prompt_ids'])
        q=(p,x['n_end'],y['M'],json.dumps(y['tab']) if arm=='x8' else '')
        if q not in seen: seen[q]=tab(x)
        y['tab'],y['by']=seen[q];assert any('l' in e for _,e in y['tab']),'no KV unit goes down'
    return D
def smoke():
    def x8(x):
        t=x_in_v(x['meta']['tab']);p=len(x['prompt_ids']);z=(p,p+x['n_end'],x['meta']['M'],False,False);assert V7.walk(t,[8]*768,*z)==V9.walk(x['meta']['tab'],*z);return t,x['meta']['by']
    put('s207x',make(rd('s179y'),'_79y','_798','x8',[8]*768,x8))
    Dp,kv,_=L.price();P=L.paths(Dp);k0=L.start(P);less=sum(264*(8-k) for k in k0);D=rd('s179y');vis=set();held=[]
    for i,x in enumerate(D['rows']): x['meta']['M']-=less
    def v(x):
        p=len(x['prompt_ids']);M=x['meta']['M'];E,e=L.solve(M,p,x['n_end'],P,kv);t=L.table(E);g=V7.walk(t,k0,p,p+x['n_end'],M,every=False);assert max(g)<=e<128*(max(g)//128+1);vis.update((w,K) for _,q in t for w,K,_ in q.get('v',[]));held.append((p,e-p,x['n_end']));return t,'plan207: (bits, K) by damage a freed byte'
    D=make(D,'_79y','_79v','v',k0,v,cells='cells_all.npz');put('s207v',D);print('(bits, K) the smoke visits',sorted(vis,reverse=True),'\nprompt, tokens held, asked',held)
def low(M,e):
    """a row ends by full memory only where the next 128 tokens do not fit even with everything at its last step (2 bit, K = 0, KV 2 bit), queues included"""
    assert 96+768*(K9.c(2)-8*264)+K9.WIN+K9.kvb((e+1)//128,[2]*64)>M,('ended with room left',M,e)
def specs(cs='abc'):
    Dp,kv,src=L.price();P=L.paths(Dp);k0=L.start(P)
    for c in cs:
        for i in(0,1):
            n=f'q179{c}50X{i}';D=rd(n);R=[]
            def v(x):
                p=len(x['prompt_ids']);M=x['meta']['M'];T=x['n_end'];assert M==S.cap(.5,S.LIM and {'a':'N4','b':'N8','c':'N16'}[c],p) and x['meta'].get('price',src['sha'])==src['sha'];E,e=L.solve(M,p,T,P,kv);t=L.table(E);g=V7.walk(t,k0,p,p+T,M,every=False);assert max(g)<=e<128*(max(g)//128+1) and (e==p+T or e%128==127),(p,e,max(g));e==p+T or low(M,e);R.append(e-p);return t,'plan207: (bits, K) by damage a freed byte'
            D=make(D,f'_79{c}50X',f'_79{c}50V','V',k0,v);X=rd(n)
            for a,b in zip(D['rows'],X['rows']): assert {q for q in a if a[q]!=b[q]}=={'rid','meta'} and {q for q in a['meta'] if a['meta'][q]!=b['meta'][q]}=={'arm','tab','by'} and set(a['meta'])==set(b['meta'])
            assert {q for q in set(D)|set(X) if D.get(q)!=X.get(q)}=={'driver','k0','rows'};put(f'q179{c}50V{i}',D);print(f'   new tokens a row can hold: {min(R)} to {max(R)} of {D["rows"][0]["n_end"]}',flush=True)
if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:])
