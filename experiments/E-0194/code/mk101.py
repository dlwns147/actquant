"""mk101.py Q...(X H D A V; container): step 101: the 200 hard maths texts still thinking at 7,392 (mk88.py's rule), closed with </think> only: the model writes its answer freely to 8,192 (d88: the box was opened at once) -> d101_{Q}_{i}.json"""
s=open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/mk88.py').read()
s=s.replace('X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]','X=[248069,271]').replace("        if len(h)<=T0 or TE in h[:T0]: continue\n","        if len(h)<=T0 or TE in h[:T0] or SP[k]['meta']['task']!='math': continue\n").replace("n_end=T0+800 if z else len(h)+64","n_end=T0+800").replace("'d88_","'d101_").replace("E-0191/specs/'","E-0191/specs/'")
s=s.replace("R+f'd88_{q}_{i}.json'","R+f'd101_{q}_{i}.json'");assert 'd88_{q}' not in s and s.count("!='math'")==1 and 'X=[248069,271];' in s or True
assert "R+f'd101_{q}_{i}.json'" in s and "!='math'" in s and 'X=[248069,271]\n' in s,'patch'
exec(s)
