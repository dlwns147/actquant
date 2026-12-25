"""sub109.py: right (natural, enforced) of recorded arms on the item sets of step 109 (429 that fit K6, 198 that fit only KU). host"""
import glob,json,sys,io,contextlib,os
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';C=os.path.dirname(os.path.abspath(__file__))
g=lambda a:{x['group'] for f in sorted(glob.glob(R+f'bd9{a}_0?.json')) for x in json.load(open(f))['rows']}
S,K=g('X6'),g('K6');sys.argv=['score106.py','read'];ns={'__name__':'__main__','__file__':C+'/score106.py'}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(open(C+'/score106.py').read(),'x','exec'),ns)
one,I,H,c,q=(ns[k] for k in('one','I0','H','c','q'));key=lambda k:str(k[1]).split('|')[-1]
import numpy as np
for nm,T in(('429 fit K6',K),('198 fit only KU',S),('all',S|K)):
    J=[k for k in I if key(k) in T];print(nm,len(J),'hard',sum(H.get(k[1],0)>=5 for k in J),'maths',sum(k[0]=='math' for k in J))
    for a in('SP','KO','JS','HC','EE'): print('  ',a,sum(one(a,k,0)>0 for k in J),sum(one(a,k,1)>0 for k in J))
    print('   EE - KO enforced',q(c(np.array([one('EE',k,1)-one('KO',k,1) for k in J]))))
