"""joint179p.py (step 179, arm PM-KVQ on a fixed 8-bit state): the driver ref172.py makes (ref144.py's text of E-0198 joint140h.py; ladder 4 > 3 > 2, plan U8 + U8h, whole state charged) with the exact window of win179.py. ref172.py and ref144.py only run a text, they do not give it: their own lines are executed here up to that last call.
Rows of kind SPs too: KV at one fixed width on the 8-bit state (pair of specs of mk179.py static8). Runs through refill179.py --driver joint179p. meta.pmk = {fin: [2] * 8, nb}: nb = blocks that fit with every layer at 2 bit under the NEW ledger (mk179.py)"""
import os
H=os.path.dirname(os.path.abspath(__file__))
def text():
    import win179
    def upto(s,a,F,**k): assert s.count(a)==1,(F,s.count(a));n=dict(__file__=F,__name__='text179',**k);exec(compile(s[:s.index(a)],F,'exec'),n);return n
    f=os.path.join(H,'ref172.py');a=upto(open(f).read(),"exec(compile(s,os.path.join(H,'ref144.py'),'exec')",f);b=upto(a['s'],"if os.environ.get('REF144')=='text'",os.path.join(H,'ref144.py'),R172=a['R']);t="all(x['meta']['j']=='PMK' for x in rows)";assert b['s'].count(t)==1;return win179.adapt(b['s'].replace(t,"all(x['meta']['j'] in('PMK','SPs') for x in rows)"),False),b['F']
