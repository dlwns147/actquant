"""joint159.py (step 159): joint158.py's driver on answers the model WRITES ITSELF. Text of the driver = joint158.text() (read at run time, nothing is edited); only the names of the CPU test differ. No tap157: that recorder needs given texts and rows of one text in step.
A row of kind Tab follows spec row meta.tab (joint158.py's docstring; made by mk159.py to the item's own limit, so it cannot depend on how long the answer gets); sampling, end rule, limit, checks and outputs = joint144.py's; kinds HjK .. run too.
OUT.j107.npz, OUT.s158.npz (token of every head's conversion) as before
usage: joint159.py --spec S --out O | joint159.py cpu159 (needs specs/c159.json)"""
import os,sys
def text():
    import joint158;s,F=joint158.text()
    for a,b in(("CPUT=sys.argv[1:]==['cpu158'];CPS='c158'","CPUT=sys.argv[1:]==['cpu159'];CPS='c159'"),("os.environ['E93_MF']='8'","os.environ['E93_MF']='4'"),("import cpu158;cpu158.go(","import cpu159;cpu159.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__':
    _t,__file__=text();__name__='joint159_driver'
    exec(compile(_t,'joint159(joint144.py)','exec'),globals());__name__='__main__'
    if CPUT: import cpu159;cpu159.go(sys.modules['__main__'])
    else: main()
