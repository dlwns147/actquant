"""setcheck210.py SPEC.. (host) = setcheck.py (text read here, not edited) that also knows arm T of step 210 at N4 .50, against settings.json as it is: T takes X's record with driver joint210; its constants must be joint210.MID, its tables X's row for row. settings.json is not touched: adding T there needs the user's word"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'setcheck.py');_s=open(_f).read()
for _a,_b in((";bad=0\n",";bad=0;C['arms']['T']=dict(C['arms']['X'],driver='joint210')\n"),("if not k or k[3] not in C['arms']:","if not k or k[3] not in C['arms'] or k[3]=='T' and k[1]+k[2]!='a50':"),("k[3] in 'XN'","k[3] in 'XNT'"),
    ("    q={r['rid'].split","    if k[3]=='T':\n        import joint210 as J\n        if d.get('mid')!=J.MID or x.get('mid')!=[[p,c.replace('dz','z')] for p,c in J.MID]: e.append(('mid',d.get('mid')))\n        if [r['meta']['tab'] for r in d['rows']]!=[r['meta']['tab'] for r in x['rows']]: e.append(('tables are not those of X',))\n    q={r['rid'].split")): assert _s.count(_a)==1,('setcheck.py has changed',_a);_s=_s.replace(_a,_b)
exec(compile(_s,_f,'exec'),globals())
