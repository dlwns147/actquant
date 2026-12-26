"""joint145.py (step 144 follow-up, arm JR) = joint144.py, whose text is read at run time (not edited; its hash is pinned), with one more kind:
  HjR  (arm JR) = HjK up to and including the conversion of the state; from then on new blocks come in at 4 bit again; when one does not fit the oldest 4-bit block goes to 3 bit; with none left at 4 bit new blocks come in at 3 bit and the oldest 3-bit block goes to 2 bit, as arm H
usage: joint145.py --spec S --out O | joint145.py cpu145 (needs specs/s145.json)"""
import os,sys,hashlib
def text():
    F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'joint144.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='68202a3a69cc5e0870dada0f435dd0f2',('joint144.py has changed',h)
    for a,b in(("CPUT=sys.argv[1:]==['cpu144'];CPS='s144'","CPUT=sys.argv[1:]==['cpu145'];CPS='s145'"),("ARMS=HK=('HKs','HjS','HjK');JT=('HjS','HjK');","ARMS=HK=('HKs','HjS','HjK','HjR');JT=('HjS','HjK','HjR');"),
        ("            if s.ev and 4 not in s.b: s.ph=3\n","            if s.ev and 4 not in s.b: s.ph=3\n            if s.j=='HjR' and s.sx==n: s.ph=4      # the state has just been converted\n"),("import cpu144;cpu144.go(","import cpu145;cpu145.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__': _t,__file__=text();exec(compile(_t,'joint145(joint144.py)','exec'),globals())
