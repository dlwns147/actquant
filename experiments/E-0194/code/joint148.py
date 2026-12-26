"""joint148.py (step 144 follow-up, arm JI, partner p75) = joint144.py, whose text is read at run time (not edited; its hash is pinned), with one more kind:
  HjI  (arm JI) = the KV block widths of HjK at every token (lowered as if the state stayed at 8 bit until HjK converts it), while the state itself goes to plan2 at HjS's token = where all blocks at 4 bit no longer fit beside the 8-bit state (= HjK's first lowering). The bytes freed until HjK's own conversion lie idle; the ledger charges what is held, so it is never above HjK's
usage: joint148.py --spec S --out O | joint148.py cpu148 (needs specs/s148.json)"""
import os,sys,hashlib
def text():
    F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'joint144.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='68202a3a69cc5e0870dada0f435dd0f2',('joint144.py has changed',h)
    for a,b in(("CPUT=sys.argv[1:]==['cpu144'];CPS='s144'","CPUT=sys.argv[1:]==['cpu148'];CPS='s148'"),("ARMS=HK=('HKs','HjS','HjK');JT=('HjS','HjK');","ARMS=HK=('HKs','HjS','HjK','HjI');JT=('HjS','HjK','HjI');"),
        ("s.x=j in JT;s.sx=None;","s.x=j in JT;s.k=s.x;s.sx=None;"),
        ("            s.ev=[]\n            while s.now()>s.M:\n                if s.x and (s.j=='HjS'","            s.ev=[];u=(s.x,s.sx)\n            if s.j=='HjI': s.x=s.k      # widths: chosen with HjK's state in the ledger\n            while s.now()>s.M:\n                if s.x and (s.j=='HjS'"),
        ("            if s.ev and 4 not in s.b: s.ph=3\n","            if s.ev and 4 not in s.b: s.ph=3\n            if s.j=='HjI':\n                s.k,(s.x,s.sx)=s.x,u\n                if s.x and XB+WIN+len(s.b)*HB(s.j,4)>s.M: s.x=False;s.sx=n      # the state itself: HjS's token\n"),
        ("import cpu144;cpu144.go(","import cpu148;cpu148.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__': _t,__file__=text();exec(compile(_t,'joint148(joint144.py)','exec'),globals())
