"""read207a.py (container, CPU; from the host: gr207a.sh) = read179a.py (its text read here, not edited) for step 207: letter V at .50 is arm V (state (bits, queue length) and KV in one queue, driver joint207), its ledger by verify207.py. At .60, .70 the letter still is the old uniform cell 2611.38968 V, so V of step 207 is refused there. Everything else, words and intervals too, is read179a.py's
  end 50 a V | grade 50 a V | read 50 a --lead V --arms V,X"""
import os,sys
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'read179a.py');_s=open(_f).read()
for _a,_b in(("V='2611.38968, V'","V='V ours, X + queue length a head' if '50' in sys.argv else '2611.38968, V'"),
    ("def ledger(n):\n","def ledger(n):\n    if spec(n)['driver']=='joint207':\n        assert n[1:].startswith('179') and n[5:8]=='50V',n;q=subprocess.run([sys.executable,HERE+'/verify207.py',n,E+n+'.jsonl'],capture_output=True,text=True,env=dict(os.environ,MK179_SPECS=SP.rstrip('/')))\n        if q.returncode: sys.exit(f'{n}: LEDGER FAIL, not graded: {(q.stdout+q.stderr)[-600:]}')\n        return\n"),
    ('"run185w.sh" if a=="Z" else','"run185w.sh" if a=="Z" else "k207.sh" if a=="V" and r=="50" else')): assert _s.count(_a)==1,('read179a.py has changed',_a);_s=_s.replace(_a,_b)
SRC=_s
if __name__=='__main__': exec(compile(_s,_f,'exec'),globals())
