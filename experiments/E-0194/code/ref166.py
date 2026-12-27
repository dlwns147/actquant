"""ref166.py: arm n-* of E-0189 (run189.sh, nearest rounding = the published codec) as the reference of joint166.py's codec 'nearest': br185.py with E-0189's br184q.py = E-0187's, whose assert on E170_DM lets 0 through (the only difference of the two files). KV 3 bit. usage, E170_DM=0: ref166.py --spec S --out O"""
import os,sys,types
assert os.environ['E170_DM']=='0';P=next(p+'/br184q.py' for p in sys.path if p.rstrip('/').endswith('E-0187/code') and os.path.exists(p+'/br184q.py'));s=open(P).read();a="assert int(os.environ.get('E170_DM', '0')) == 1";assert s.count(a)==1
m=types.ModuleType('br184q');m.__file__=P;sys.modules['br184q']=m;exec(compile(s.replace(a,"assert int(os.environ.get('E170_DM', '0')) in (0, 1)"),P,'exec'),m.__dict__)
import br185;assert br185.br184q is m;br185.main()
