"""mk144c.py (host or container): step 144 on class c = N16 (limit 24,576 written tokens, 25 texts a part, 8 parts a seed: 00..07 seed 1, 08..15 seed 2). Everything is mk144.py's (imported, not edited); only the parts of a seed and the launcher's name differ
  specs     mk144.py go c -> bd44cJS_00..15, bd44cJK_00..15
  parts     every spec against N16.json's class and the rival's bd40cK_KK: same items, seeds, prompts, order, limits; one seed a part
  check [K | H] SPEC..   = mk144.py check
  end | end1 | end2 cJS|cJK   end rule of all 16 / the first 8 / the last 8 parts -> e35_d44cJS(1|2)        grade | grade1 | grade2 cJS|cJK   -> results/pu_d44cJS(1|2)_*. Prints no score"""
import json,os,sys,inspect
import mk144 as Z
S2=lambda f:int(f[-7:-5])>=8
def sub(s,*q):
    for a,b in q: assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s
def end(a,k):
    s=sub(inspect.getsource(Z.end),("'0[0-3]' if one else '[0-9][0-9]'","'[0-9][0-9]'"),("    for f in sorted(","    for f in filter(KEEP,sorted("),(".json\")):",".json\"))):"),("{'1' if one else ''}","{K_}"))
    ns=dict(vars(Z),K_=k,KEEP={'':lambda f:True,'1':lambda f:not S2(f),'2':S2}[k]);exec(s,ns);ns['end'](a)
def grade(a,k):
    f='grade140s.py' if k else 'grade140.py';s=open(os.path.join(Z.HERE,f)).read()
    s=sub(s,(f"f'bd40{{a}}_{'0[0-3]' if k else '[0-9][0-9]'}.json'","f'bd44{a}_[0-9][0-9].json'"),("S=sorted(glob.glob(","S=sorted(f for f in glob.glob("),(".json'));miss=",".json') if KEEP(f));miss="),(f"N='d40'+a+'1'" if k else "N='d40'+a",f"N='d44'+a+'{k}'"))
    s=s.replace('mk140.py end','mk144c.py end').replace('end140s.py','mk144c.py end'+k).replace('run140s.sh','run144c.sh').replace('run140.sh','run144c.sh');n=dict(__name__='__main__',__file__=os.path.join(Z.HERE,f),KEEP={'':lambda f:True,'1':lambda f:not S2(f),'2':S2}[k]);sys.argv=[f,a];sys.modules['mk140']=Z.M;exec(compile(s,f,'exec'),n)
def parts():
    N={}
    for a in Z.KIND:
        L=[]
        for i in range(16):
            x,y=(Z.rd(n)['rows'] for n in(f'bd44c{a}_{i:02d}',f'bd40cK_{i:02d}'));q=lambda r:(r['group'],r['seed'],r['prompt_ids'],r['n_end'],r['meta']['M'],r['meta']['last'],r['rid'][-1]);assert list(map(q,x))==list(map(q,y)) and len(x)==25 and {r['rid'][-1] for r in x}=={'12'[i>7]} and all(r['n_end']==24576 for r in x),(a,i);L+=[(r['group'],r['rid'][-1]) for r in x]
        assert len(set(L))==400 and len({g for g,_ in L})==200;N[a]=max(len(r['prompt_ids']) for i in range(16) for r in Z.rd(f'bd44c{a}_{i:02d}')['rows'])
    print('bd44cJS, bd44cJK 00..15 = bd40cK 00..15: items, seeds, prompts, order, limits; 25 texts a part, 200 items x 2 seeds, 00..07 seed 1, 08..15 seed 2; longest prompt',N,'PASS')
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check': sys.argv=['mk144.py',w,*v];exec(compile(open(os.path.join(Z.HERE,'mk144.py')).read(),'mk144.py','exec'),dict(__name__='__main__',__file__=os.path.join(Z.HERE,'mk144.py')))
    elif w=='parts': parts()
    else:
        k=w[-1] if w[-1] in '12' else '';f=dict(end=end,grade=grade)[w[:len(w)-len(k)]];assert v[0] in('cJS','cJK'),v;f(v[0],k)
