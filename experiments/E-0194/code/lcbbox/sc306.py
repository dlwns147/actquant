"""sc306.py ROWS OUT (in the box: no network): scores of step 306. Each task by its own published grader; the answer is what stands after </think>; no </think> = no answer"""
import json,sys,os,re,types;os.environ['LCB_V']='6';sys.path[:0]=['/data/rg/lib'];import lcb99 as L;from multiprocessing.pool import ThreadPool;from multiprocessing import Pool
def bbeh():
    s=open('/data/bbeh_evaluate.py').read();m={};exec(s[:s.index('# Examples')],m);return m['evaluate_correctness']
def one(x):
    t=x['text'].replace('<|im_end|>','');a=t.split('</think>')[-1].strip() if '</think>' in t else ''
    k=x['task']
    try:
        if not a: v=0
        elif k=='gpqa':
            m=re.findall(r'"?answer"?\s*[:=]?\s*\**\s*["\'(]*\s*([ABCD])\b',a,re.I) or re.findall(r'\b([ABCD])\b',a);v=bool(m) and m[-1].upper()==x['gold']
        elif k=='bbeh': v=bbeh()(a,x['gold'])
        elif k=='kor':
            sys.modules.setdefault('utils',types.ModuleType('utils'));c=types.ModuleType('utils.common');c.read_json_or_jsonl_with_idx=None;sys.modules['utils.common']=c;sys.path[:0]=['/data/kor_eval'];import eval_utils as E;g=x['gold'];v=E.evaluate_response_vs_answer(a,g['answer'],x['level'],g['rule_id'],g['idx'])
        elif k=='rg':
            from rgload import rg;i=int(x['id'].split('|')[2]);d=rg.create_dataset(x['level'],seed=306,size=10);m=re.findall(r'<answer>(.*?)</answer>',a,re.S);v=d.score_answer((m[-1] if m else a).strip('\n'),d[i])>=.99
    except Exception as e: return dict(id=x['id'],value=0.,why=repr(e)[:200])
    return dict(id=x['id'],value=float(v))
if __name__=='__main__':
    X=[json.loads(l) for l in open(sys.argv[1])];P=[x for x in X if x['task']=='lcb'];R={r['question_id']:r for r in map(json.loads,open(f'{L.D}/livecodebench_data/test6.jsonl'))} if P else {}
    o=ThreadPool(8).map(lambda x:dict(id=x['id'],**L.run(L.extract(x['text']),L.tests(R[x['gold']]))),P,chunksize=1)
    with Pool(8) as p: o+=p.map(one,[x for x in X if x['task']!='lcb'],chunksize=4)
    json.dump(o,open(sys.argv[2],'w'));print('scored',len(o),'errors',sum('why' in q for q in o))
