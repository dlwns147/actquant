"""par.py ROWS OUT: lcb99.py score over 8 processes (inside a container with no network; code and data read-only)"""
import json,sys,os;os.environ['LCB_V']='6';import lcb99 as L;from multiprocessing.pool import ThreadPool
R={r['question_id']:r for r in map(json.loads,open(f'{L.D}/livecodebench_data/test6.jsonl'))};X=[json.loads(l) for l in open(sys.argv[1])]
f=lambda x:dict(id=x['id'],code=len(L.extract(x['text'])),**L.run(L.extract(x['text']),L.tests(R[x['id'].split('|',1)[1]])))
o=ThreadPool(8).map(f,X,chunksize=1);json.dump(o,open(sys.argv[2],'w'));print('scored',len(o),'pass',sum(q['value'] for q in o))
