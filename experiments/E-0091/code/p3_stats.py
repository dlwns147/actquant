import json,sys,zipfile,numpy as np,pandas as pd
sys.path.insert(0,"/SSD/actquant_rloop/E-0091/p3dl/lp/LongProc-main")
from transformers import AutoTokenizer
from longproc.longproc_data import load_longproc_data
D="/SSD/actquant_rloop/E-0091/p3dl/"
tok=AutoTokenizer.from_pretrained("/SSD/huggingface/Qwen/Qwen3-8B")
def n(s): return len(tok(s,add_special_tokens=False)['input_ids'])
def dist(a):
    a=np.array(a); 
    if len(a)==0: return None
    return dict(min=int(a.min()),p10=int(np.percentile(a,10)),med=int(np.median(a)),p90=int(np.percentile(a,90)),max=int(a.max()))
R={}
def add(name,ins,outs=None):
    ins=np.array(ins); R[name]=dict(n=len(ins),inp=dist(ins),ge16k=int((ins>=16384).sum()),ge32k=int((ins>=32768).sum()),out=dist(outs) if outs else None)
    print(name,R[name],flush=True)
root=D+"lp/LongProc-main/data"
for ds in ["html_to_tsv_0.5k","html_to_tsv_2k","html_to_tsv_8k","pseudo_to_code_0.5k","pseudo_to_code_2k","path_traversal_0.5k","path_traversal_2k","path_traversal_8k","countdown_0.5k","countdown_2k","countdown_8k","tom_tracking_0.5k","tom_tracking_2k","tom_tracking_8k","travel_planning_all"]:
    try:
        data,_=load_longproc_data(ds,root)
        add("LongProc "+ds,[n(x["input_prompt"]) for x in data],[n(x["reference_output"]) if isinstance(x["reference_output"],str) else n(json.dumps(x["reference_output"])) for x in data])
    except Exception as e: print("FAIL",ds,repr(e)[:200])
z=zipfile.ZipFile(D+"longbench.zip")
for t in ["gov_report","qmsum","multi_news"]:
    rows=[json.loads(l) for l in z.open(f"data/{t}.jsonl")]
    add("LongBench "+t,[n(r["context"])+n(r["input"]) for r in rows],[n(r["answers"][0]) for r in rows])
lb=json.load(open(D+"lb2.json"))
add("LongBench-v2 all",[n(r["context"])+n(r["question"]) for r in lb])
import collections
c=collections.Counter(r["length"] for r in lb); print(c); R["lb2_len"]=c
for f in ["summarization","longdep_qa"]:
    rows=[json.loads(l) for l in open(D+f"loogle_{f}.jsonl")]
    print(f,len(rows),list(rows[0].keys()))
    if f=="summarization":
        add("LooGLE summarization",[n(r["input"]) for r in rows],[n(r["output"]) if isinstance(r["output"],str) else n(str(r["output"])) for r in rows])
    else:
        ins=[];outs=[];typ=[]
        for r in rows:
            qa=r["qa_pairs"]; qa=json.loads(qa) if isinstance(qa,str) else qa
            ni=n(r["input"])
            for q in qa:
                ins.append(ni+n(q["Q"])); outs.append(n(q["A"])); typ.append(q.get("T"))
        add("LooGLE longdep_qa (per QA)",ins,outs)
        R["loogle_types"]=dict(collections.Counter(typ))
        for t in set(typ):
            k=[i for i,x in enumerate(typ) if x==t]
            add(f"  LooGLE longdep type={t}",[ins[i] for i in k],[outs[i] for i in k])
z=pd.read_parquet(D+"zebra_grid.parquet")
add("ZebraLogic grid (puzzle prompt only)",[n(p) for p in z.puzzle],None)
R["zebra_sizes"]=dict(collections.Counter(z["size"]))
for nm,fl in [("AIME2025",["aime25_1.jsonl","aime25_2.jsonl"])]:
    rows=[json.loads(l) for f in fl for l in open(D+f)]; print(rows[0].keys()); add(nm,[n(r["question"]) for r in rows])
rows=[json.loads(l) for l in open(D+"hello.jsonl")]
add("HelloBench (all)",[n(r["instruction"]) for r in rows]); 
R["hello_cats"]=dict(collections.Counter(r["category"] for r in rows))
rows=[json.loads(l) for l in open(D+"lw_bench.jsonl")]
add("LongWriter-bench (prompt)",[n(r["prompt"]) for r in rows]); R["lw_len"]=dict(collections.Counter(r["length"] for r in rows)) 
json.dump(R,open("results/probes/p3_stats.json","w"),indent=1,default=str)
