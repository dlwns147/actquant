import json,sys,collections,numpy as np,pandas as pd,datasets
sys.path.insert(0,"/SSD/actquant_rloop/E-0091/p3dl/lp/LongProc-main")
from transformers import AutoTokenizer
from longproc.longproc_data import load_longproc_data
D="/SSD/actquant_rloop/E-0091/p3dl/"
tok=AutoTokenizer.from_pretrained("/SSD/huggingface/Qwen/Qwen3-8B")
def n(s): return len(tok(s,add_special_tokens=False)['input_ids'])
def dist(a):
    a=np.array(a); return None if len(a)==0 else dict(min=int(a.min()),p10=int(np.percentile(a,10)),med=int(np.median(a)),p90=int(np.percentile(a,90)),max=int(a.max()))
R={}
def add(name,ins,outs=None):
    ins=np.array(ins); R[name]=dict(n=len(ins),inp=dist(ins),ge16k=int((ins>=16384).sum()),ge32k=int((ins>=32768).sum()),out=dist(outs) if outs else None); print(name,R[name],flush=True)
root=D+"lp/LongProc-main/data"
for ds in ["travel_planning_2k","travel_planning_8k"]:
    data,_=load_longproc_data(ds,root)
    add("LongProc "+ds,[n(x["input_prompt"]) for x in data],[n(x["reference_output"]) if isinstance(x["reference_output"],str) else n(json.dumps(x["reference_output"])) for x in data])
rows=[json.loads(l) for l in open(D+"loogle_summarization.jsonl")]
add("LooGLE summarization",[n(r["context"]) for r in rows],[n(r["answer"]) for r in rows])
rows=[json.loads(l) for l in open(D+"loogle_longdep_qa.jsonl")]
add("LooGLE longdep_qa (question+context)",[n(r["context"])+n(r["question"]) for r in rows],[n(r["answer"]) for r in rows])
R["loogle_longdep_example_q"]=[r["question"][:120] for r in rows[:3]]
z=pd.read_parquet(D+"zebra_grid.parquet")
add("ZebraLogic grid (puzzle only)",[n(p) for p in z.puzzle],[n(json.dumps(s)) for s in z.solution])
R["zebra_sizes"]=dict(collections.Counter(z["size"]))
rows=[json.loads(l) for f in ["aime25_1.jsonl","aime25_2.jsonl"] for l in open(D+f)]
add("AIME2025",[n(r["question"]) for r in rows])
for nm,pat in [("AIME2024","HuggingFaceH4___aime_2024"),("MATH-500","HuggingFaceH4___math-500")]:
    import glob; f=glob.glob(f"/SSD/huggingface/datasets/{pat}/default/*/*/*.arrow")[0]
    ds=datasets.Dataset.from_file(f); c=ds.column_names
    add(nm+" (problem; out=reference solution)",[n(x) for x in ds["problem"]],[n(x) for x in ds["solution"]] if "solution" in c else None)
rows=[json.loads(l) for l in open(D+"hello.jsonl")]
add("HelloBench (all)",[n(r["instruction"]) for r in rows]); R["hello_cats"]=dict(collections.Counter(r["category"] for r in rows))
rows=[json.loads(l) for l in open(D+"lw_bench.jsonl")]
add("LongWriter-bench (prompt)",[n(r["prompt"]) for r in rows]); R["lw_len"]=dict(sorted(collections.Counter(r["length"] for r in rows).items()))
rows=[json.loads(l) for l in open(D+"lcb6.jsonl")]
add("LiveCodeBench test6 file (v6 increment)",[n(r["question_content"]) for r in rows]); R["lcb_keys"]=list(rows[0].keys()); R["lcb_dates"]=[min(r["contest_date"] for r in rows),max(r["contest_date"] for r in rows)]
json.dump(R,open("results/probes/p3_stats2.json","w"),indent=1,default=str)
