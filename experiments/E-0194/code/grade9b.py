"""grade9b.py gate | arms (host): the counters of the 9B by the 4B's graders, read from the 9B's tree. gate = grade268.py (arm A, the uncompressed 9B; FROZEN GATE, plan.md, p146: >= 60 % of the lines right and >= 90 % end by themselves; step 268's own verdict line printed there, 95 % and 5 slips, does not decide). arms = grade269b.py (rules frozen there; windows .50: lines 116 to 260, .60: 215 to 405, the same blocks because bytes and prompts are the 4B's), with G beside"""
import os,sys
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);R=os.environ.get('R9B','/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/q9root/')
if sys.argv[1]=='gate': import grade268 as G;G.D=R;sys.argv=sys.argv[:1];G.main()
else:
    import grade269 as G;G.D=R;s=open(H+'/grade269b.py').read()
    for a,b in(("I='PM-KVQ, GGA+PW 6 bit')","I='PM-KVQ, GGA+PW 6 bit',G='GGA+PW + fixed KV')"),("for b in 'NAHI':","for b in 'NAHIG':")): assert s.count(a)==1,a;s=s.replace(a,b)
    sys.argv=sys.argv[:1];exec(compile(s,H+'/grade269b.py','exec'),dict(__name__='__main__',__file__=H+'/grade269b.py'))
