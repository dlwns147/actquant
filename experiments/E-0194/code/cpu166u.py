"""cpu166u.py = cpu166.py for joint166u.py (V166 = U8 | U4 | UE). cpu166.py (container, CPU): cpu162b.py (text read at run time) for joint166.py + refill166.py
  text | all      text: every driver of refill166.py takes its changes and compiles. all: V166 = SG | PG | SA: 11 rows of kinds SPs, LzO (PG: PMK), unchanged br185.main with 11 slots against refill with 3 / 11 slots, other order, stopped and started again: tokens, records, ledger, crc of the KV blocks and state codes (cpu162b.py cmp)
  dry SPEC        a real spec up to the first call of the engine
Stubs as cpu162b.py; the state's kernels are not run (smoke s166)"""
import os,sys
H=os.path.dirname(os.path.abspath(__file__));F=os.path.join(H,'cpu162b.py');s=open(F).read();V=os.environ.get('V166','U8');os.environ['V166']=V
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),n,a);s=s.replace(a,b)
r("'cpu162b.py'),'one'","'cpu166u.py'),'one'");r("import refill162b as M","import refill166u as M",3);r("        if d in TABS: import importlib;t,F=","        if d in TABS or d=='joint166u': import importlib;t,F=");r("PT=dict(","PT=dict(DB7=A+'/E-0189/plans/DB7.pt',")
r("E191_CMP=S['cmp']","E191_CMP=(S['plan']+'_u2' if S['cmp']=='NONE' else S['cmp'])",2);r("if d!='joint138'","if d not in('joint138','joint166u')",2)
r("    if d=='joint138':\n        pm=","""    if d=='joint166u':
        far=1<<40;Q=6998368
        for i in range(9):
            j='SPs';p=(217,390,300,500,217,217,883,150,333)[i];n=(400,1100,900,700,900,1000,800,420,650)[i];row(j,p,n,(0,0,0,333,0,0,0,0,470)[i],Q+WIN+blk(p+n)*B2+(1<<30),x=1,res='A2F' if os.environ['V166'] in('SA','SB') else 'NONE',gate=1)
        if os.environ['V166']=='PG':
            for i in(0,1,4,5,7,8): m=R[i]['meta'];R[i].update(rid=f'r{i}_PMK');nb=max(blk(len(R[i]['prompt_ids'])+R[i]['n_end'])+1,8*blk(len(R[i]['prompt_ids'])));m.update(j='PMK',arm='PMK',pmk=dict(fin=[2]*8,nb=nb),M=Q+WIN+32768+nb*589824)
        for i,t in ((1,300),(3,200),(4,700),(6,257),(8,30)): R[i]['meta']['think']=t
        sys.path.append(HERE);import mk166u;h={a:b for a,b in mk166u.head(os.environ['V166'],3).items() if a!='mf'}
    elif d=='joint138':
        pm=""")
r("for j,n,cap in(('LzO' if d=='joint138' else 'HjK',260,520),('LzJ' if d=='joint138' else 'HKs',333,640)):","for j,n,cap in((('SPs',260,520),) if d=='joint166u' else (('LzO' if d=='joint138' else 'HjK',260,520),('LzJ' if d=='joint138' else 'HKs',333,640))):")
r("hk(860)));x=R[-1]","hk(860)),**(dict(x=1) if d=='joint166u' else {}));x=R[-1]");r("row(j,217+len(R),cap,0,","row(j,217+len(R),cap,0,1<<40 if j=='SPs' else ");r("    for x in R: x['meta']['end']=","    if d=='joint166u': R[-1]['meta'].update(res=R[0]['meta']['res'],gate=1,x=1);row('SPs',228,600,0,1<<40,x=1,res=R[0]['meta']['res'],gate=1)\n    for x in R: x['meta']['end']=")
r("                for q in range(24): C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']==2,:,0]+=1\n","""                C.BUF.setdefault('Y',z(N,32,128,128))
                if XL:
                    XL.TE=40;ax=[(st[q]['aux'],st[q]['aux'].clone()) for q in range(24)];[g['xl_layer'](q,lay[q],st[q]) for q in range(24)]
                    for r in live: C.BUF['Y'][r]=R.SWM.mat(lay[23],st[23],r,23,int(d170.TT[r])-1)
                    [x.copy_(y_) for x,y_ in ax]
                for q in range(24): C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']==2,:,0]+=1
""")
r("                for q in range(24): st[q]['f32'][r]=c1.layers[q].recurrent_states[0][0]\n","                for q in range(24):\n                    st[q]['f32'][r]=c1.layers[q].recurrent_states[0][0]\n                    if XL: st[q]['codes'][r]=torch.randint(0,256,st[q]['codes'][r].shape,generator=gq).to(u8);st[q]['aux'][r]=torch.rand(st[q]['aux'][r].shape,generator=gq).half()+.5\n")
r("d170.TT.add_(1);lg=[]","d170.TT.add_(1);lg=[]")
r("allrun(sys.argv[2:] or [","allrun(['joint166u'] or [")
r("assert torch.equal(x.half().float(),x),'the step reads more than FP16'","assert g['levels'](x)<=2**g['UN']['b'],'the step reads more than the levels'")
exec(compile(s,F,'exec'),globals())
