"""mk164b.py: mk164.py with two faults of its smoke test corrected (its text read at run time; the file itself is read by running jobs and not edited)
  a KV unit lowered before any block is stored (prompt of 57 tokens) changes nothing until the first block is written, at 256 tokens: that is the row's first event
  s164o: rows that stand for unit rows are R, and so have no cap
usage as mk164.py; `s164o` writes that spec alone"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);_f=os.path.join(HERE,'mk164.py');_s=open(_f).read()
for a,b in(("(\"if c<e and not k[c:\"","(\"first[r]=min(ev) if ev else 1<<30\",\"first[r]=EFF(T,ev,blk) if ev else 1<<30\",1),(\"if c<e and not k[c:\""),("M8=as161.load('mk158');","M8=as161.load('mk158');M8.EFF=lambda T,ev,blk:min(256 if set(T[m])<={'l','via3'} and not blk(m) else m for m in ev);"),("f=min(T);A=","f=M8.EFF(T,sorted(T),blk);A="),("y['meta'].update(j='HkR'))","y['meta'].update(j='HkR',M=FAR))"),
    ("def spec():\n","def s164o():\n    o=[]\n    for r in rd('s164')['rows']: y=json.loads(json.dumps(r));'tab' in y['meta'] and unit(M8.table(y)) and (y['meta'].pop('tab'),y['meta'].update(j='HkR',M=FAR));o.append(y)\n    put('s164o',o)\ndef spec():\n"),("dict(spec=spec,","dict(spec=spec,s164o=s164o,")): assert _s.count(a)==1,(_s.count(a),a);_s=_s.replace(a,b)
if __name__=='__main__':
    exec(compile(_s,_f+' (b)','exec'),globals())
else:
    import types;_m=types.ModuleType('mk164');_m.__file__=_f;sys.modules['mk164']=_m;exec(compile(_s,_f+' (b)','exec'),_m.__dict__);sys.modules[__name__]=_m
