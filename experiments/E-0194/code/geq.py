"""geq.py (host): numeric re-check of the maths grader: forced and own answers of 4 plans on the 200 hard maths, value of the last \\boxed{} against gold by evaluating simple LaTeX (frac, sqrt, pi, powers, degrees)"""
import re,math,runpy,sys
sys.argv=['x'];import io,contextlib,os
h=os.path.dirname(os.path.abspath(__file__));exec(open(h+'/mread.py').read().split('for x,y in((')[0])
def val(s):
    s=str(s);s=re.sub(r'\\text\{[^}]*\}|\\(left|right|,|;|!|quad)|\^\\circ|\^\{\\circ\}|°|\$|\\ ','',s).replace('\\dfrac','\\frac').replace('\\tfrac','\\frac').replace('\\cdot','*').replace('\\times','*').replace('\\pi','(pi)').replace(' ','').replace('\\%','').replace('%','')
    s=re.sub(r'(?<=\d),(?=\d{3})','',s);s=re.sub(r'^[a-zA-Z]=','',s)
    s=re.sub(r'\\frac(\d)(\d)',r'\\frac{\1}{\2}',s);s=re.sub(r'\\sqrt(\d)',r'\\sqrt{\1}',s)
    for _ in range(12):
        t=re.sub(r'\\sqrt\{([^{}]*)\}',r'(sqrt(\1))',s);t=re.sub(r'\\sqrt\[(\d)\]\{([^{}]*)\}',r'((\2)**(1/\1))',t);t=re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}',r'((\1)/(\2))',t);t=re.sub(r'\^\{([^{}]*)\}',r'**(\1)',t)
        if t==s: break
        s=t
    s=s.replace('^','**');s=re.sub(r'(?<=[\d)])(?=\()','*',s);s=re.sub(r'(?<=\))(?=\d)','*',s)
    if '\\' in s or not re.fullmatch(r'[\d.+\-*/()sqrtpi]*',s): return None
    try: return float(eval(s,{'__builtins__':{}},dict(sqrt=math.sqrt,pi=math.pi)))
    except Exception: return None
def lb(t):
    i=t.rfind('\\boxed{')
    if i<0: return None
    d=0
    for j in range(i+6,len(t)):
        d+=(t[j]=='{')-(t[j]=='}')
        if d==0: return t[i+7:j]
new={a:0 for a in AR};ch={}
for a in AR:
    n=0;W=[]
    for i,o in ok[a].items():
        r=R[a][i];x=lb(D[a][i]) if i in D[a] else (lb(r['text'].split('</think>')[-1]) if len(r['gen_ids'])<=8192 and not r['hit_cap'] else None);g,v=val(r['gold']),None if x is None else val(x);e=g is not None and v is not None and abs(g-v)<1e-6*max(1,abs(g))
        if e and not o: W.append((i,r['gold'],x));ch[a,i]=1
        n+=g is None
    print(a,'right as graded',sum(ok[a].values()),'equal in value but graded wrong',len(W),W[:8],'gold not readable here',n)
v2={a:np.array([100.*(ok[a][k[1]] or (a,k[1]) in ch) for k in I]) for a in AR}
for a,b in(('A2u','HC'),('A2u','HX'),('HC','HX'),('HX','DB7'),('A2u','DB7')): print(a,'-',b,'corrected',q(c(v2[a]-v2[b])),'| right',v2[a].mean(),v2[b].mean())
