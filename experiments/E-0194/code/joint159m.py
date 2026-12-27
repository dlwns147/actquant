"""joint159m.py (step 159 M): joint159b.py's driver (state heads 8 > 6 > 4 > last by table, stores of spec head 'mid') on answers the model WRITES ITSELF, as joint159.py does it for 8 > last. Text = joint159b.text(), read at run time, nothing is edited; only the names of the CPU test differ. No tap157 (that recorder needs given texts)
Row kinds, sampling, end rule, limit, checks, outputs = joint159.py's; per head OUT.s159.npz (state159b.py) in place of OUT.s158.npz. A spec without 'mid' and with tables of joint159.py = joint159.py bit for bit (smoke s163m)
usage: joint159m.py --spec S --out O | joint159m.py cpu159m (needs specs/c163m.json)"""
import os,sys
def text():
    import joint159b;s,F=joint159b.text()
    for a,b in(("CPUT=sys.argv[1:]==['cpu159b'];CPS='c159b'","CPUT=sys.argv[1:]==['cpu159m'];CPS='c163m'"),("os.environ['E93_MF']='8'","os.environ['E93_MF']='4'"),("import cpu159b;cpu159b.go(","import cpu159m;cpu159m.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__':
    _t,__file__=text();__name__='joint159m_driver'
    exec(compile(_t,'joint159m(joint144.py)','exec'),globals());__name__='__main__'
    if CPUT: import cpu159m;cpu159m.go(sys.modules['__main__'])
    else: main()
