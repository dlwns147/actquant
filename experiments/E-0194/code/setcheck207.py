"""setcheck207.py SPEC.. (host) = setcheck.py (text read here, not edited) that also knows arm V of step 207 at .50, against settings.json as it is: V takes X's record (cmp, codec, signs, cap, items, seeds), driver joint207; its queue lengths at 8 bit must be plan207's (key k0). settings.json itself is not touched: adding V there needs the user's word"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'setcheck.py');_s=open(_f).read()
for _a,_b in((";bad=0\n",";bad=0;C['arms']['V']=dict(C['arms']['X'],driver='joint207')\n"),("if not k or k[3] not in C['arms']:","if not k or k[3] not in C['arms'] or k[3]=='V' and k[2]!='50':"),("k[3] in 'XN'","k[3] in 'XNV'"),
    ("    q={r['rid'].split","    if k[3]=='V':\n        import plan207 as P7\n        if d.get('k0')!=P7.start(P7.paths(P7.price()[0])): e.append(('k0 is not plan207\\'s',))\n    q={r['rid'].split")): assert _s.count(_a)==1,('setcheck.py has changed',_a);_s=_s.replace(_a,_b)
exec(compile(_s,_f,'exec'),globals())
