"""joint152.py (step 152, arm JL, partner p78) = joint144.py, whose text is read at run time (not edited; its hash is pinned), with one more kind:
  HjL  (arm JL) = HjK, but the state stays at 8 bit until EVERY block is at 2 bit and the next still does not fit: blocks 4 > 3, then 3 > 2, then the state once to plan2; blocks written after that start at 3 bit again and go to 2 when full
usage: joint152.py --spec S --out O | joint152.py cpu152 (needs specs/s152.json)"""
import os,sys,hashlib
def text():
    F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'joint144.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='68202a3a69cc5e0870dada0f435dd0f2',('joint144.py has changed',h)
    for a,b in(("CPUT=sys.argv[1:]==['cpu144'];CPS='s144'","CPUT=sys.argv[1:]==['cpu152'];CPS='s152'"),("ARMS=HK=('HKs','HjS','HjK');JT=('HjS','HjK');","ARMS=HK=('HKs','HjS','HjK','HjL');JT=('HjS','HjK','HjL');"),
        ("if s.x and (s.j=='HjS' or 4 not in s.b): s.x=False","if s.x and (s.j=='HjS' or 4 not in s.b and (s.j!='HjL' or 3 not in s.b)): s.x=False"),
        ("import cpu144;cpu144.go(","import cpu152;cpu152.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__': _t,__file__=text();exec(compile(_t,'joint152(joint144.py)','exec'),globals())
