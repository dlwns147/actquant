"""mk342.py (host): step 342 = step 340 at the SECOND settled cap, .60 of each text's own full memory: the 100 counter texts of step 318, same seeds and end (14,336), present method G (fill) and the four settled PM-KVQ rivals N, A, H, I (mk340.py kd6). mk318c.py's own text with the cap and the names changed.
FROZEN 12-31 14:5x before output, as mk340.py: G - best of the four, right lines of 720 (a) all lines, (b) lines both wrote; lead told when the simultaneous interval over the four is above 0; write rule differs (question 4): not credited to allocation alone. Uncompressed row = ucd318 (same texts)"""
import re
s=open('mk318c.py').read();n=[s.count(x) for x in('int(.5*full)','kd1','step318')];assert n[0]==1,n;s=s.replace('int(.5*full)','int(.6*full)').replace('kd1','kd6').replace("'step318'","'step342'")
k=s.index("json.dump(dict(rows=[dict(rid=r['rid'][:-6]+'U'");e=s.index("ucd318.json','x'))",k)+len("ucd318.json','x'))");s=s[:k]+'None'+s[e:]
exec(compile(s,'mk318c@.6','exec'))
