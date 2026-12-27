"""twin194.py send | watch: runs that wait in gs14's line get a twin in Slurm (user 12-27 23:05: use Slurm as much as possible); the first copy to start wins.
 send   one Slurm run (lab.py run) for every gs14 run of ours still QUEUED that has none -> twin194.json {spec: [gs14 run, Slurm run]}
 watch  every 20 s: Slurm copy running and the gs14 one still queued -> the gs14 one is withdrawn (its own process group, as printed at launch); gs14 one started and the Slurm one pending -> scancel of that job. Both started: both run on. Ends when no pair is open"""
import json,os,re,subprocess as sp,sys,signal,time
B='experiments/E-0194/';F=B+'twin194.json';X='/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/';H=os.path.abspath(B+'code')
def runs():
    o={}
    for l in open(B+'jobs.jsonl'):
        try:d=json.loads(l)
        except ValueError: continue
        if d.get('run_id'): o.setdefault(d['run_id'],{}).update(d)
    return o
log=lambda r:open(B+f'runs/{r.split("-")[-1]}/log.txt').read()
def queued(r): L=log(r).strip().split('\n');return len(L)==1 and L[0].startswith('QUEUED')
def alive(r,R):
    p=R[r].get('pid');a=sp.run(['ps','-ww','-o','pgid=,args=','-p',str(p)],capture_output=True,text=True).stdout.strip() if p else '';return bool(a) and r in a
def where(r,R): return 'started' if not queued(r) else 'waits' if alive(r,R) else 'gone'      # a withdrawn run's log says QUEUED for ever (12-27 23:1x: 111 twins of withdrawn runs were sent and cancelled, none had started)
def pool(s): return dict(PART='L40S,RTXPro6000',QOS='normal',EXCL='n95')
def send():
    T=json.load(open(F)) if os.path.exists(F) else {}
    R=runs()
    for r,d in R.items():
        m=re.search(r"gs14b\.sh '?\{gpu\}'? (run\w+\.sh) (\w+)$",d.get('cmd',''))
        if not m or m[2] in T or where(r,R)!='waits': continue
        e=[f'{k}={v}' for k,v in pool(m[2]).items()];q=sp.run([sys.executable,'scripts/lab.py','run','E-0194','--gpus','1','--hours',str(d['hours']),'--note',f'Slurm twin of {r} ({m[2]}): whichever starts first runs, the other is taken back','--','env',*e,'bash',H+'/sjobcmd194q.sh',m[2],f'bash {X}{m[1]} {m[2]}'],capture_output=True,text=True);k=re.search(r'(E-0194-r\d+) started',q.stdout+q.stderr)
        if not k: print(m[2],'NOT SENT',(q.stdout+q.stderr)[-300:]);break
        T[m[2]]=[r,k[1]];json.dump(T,open(F+'.new','w'),indent=0);os.replace(F+'.new',F);print(m[2],r,k[1],e[0],flush=True)
def watch():
    done=set();P={}
    while True:
        T=json.load(open(F));R=runs();q=sp.run(['squeue','-h','-u',os.environ['USER'],'-o','%i %T'],capture_output=True,text=True)
        if q.returncode==0:
            st=dict(l.split() for l in q.stdout.splitlines() if len(l.split())==2)
            for s,(g,k) in T.items():
                if s in done: continue
                m=re.search(r'^(\d+)\s*$',log(k),re.M) or re.search(r'Submitted batch job (\d+)',log(k))
                if not m: continue
                j=m[1];z=where(g,R)
                if z=='gone': print(s,g,'was withdrawn; the Slurm copy stays',flush=True);done.add(s);continue
                w=z=='waits'
                if w and st.get(j)=='RUNNING':
                    p=R[g]['pid'];a=sp.run(['ps','-ww','-o','pgid=,args=','-p',str(p)],capture_output=True,text=True).stdout.strip()
                    if a and a.split()[0]==str(p) and g in a: os.killpg(p,signal.SIGTERM);print(time.strftime('%H:%M'),s,'runs in Slurm',j,';',g,'withdrawn',flush=True);done.add(s)
                elif not w and st.get(j)=='PENDING': sp.run(['scancel',j]);print(time.strftime('%H:%M'),s,'runs on gs14; Slurm job',j,'cancelled',flush=True);done.add(s)
                elif not w and j not in st: done.add(s)
                elif not w and st.get(j)=='RUNNING': print(s,'runs in both places',flush=True);done.add(s)
                elif w and j not in st: P[s]=P.get(s,0)+1;P[s]>15 and (print(s,'Slurm job gone, gs14 copy waits on',flush=True),done.add(s))
        if len(done)==len(T): print('no pair open');return
        time.sleep(20)
{'send':send,'watch':watch}[sys.argv[1]]()
