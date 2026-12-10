import urllib.request as u, os, sys
D="/SSD/actquant_rloop/E-0091/p3dl/"
gh="https://raw.githubusercontent.com/princeton-pli/LongProc/main/data/"
L=[(gh+f"{t}/{t}_{k}.json",f"lp_{t}_{k}.json") for t,ks in {"html_to_tsv":["0.5k","2k","8k"],"pseudo_to_code":["0.5k","2k"],"path_traversal":["0.5k","2k","8k"],"countdown":["0.5k","2k","8k"],"travel_planning":["all"],"tom_tracking":["0.5k","2k","8k"]}.items() for k in ks]
hf="https://huggingface.co/datasets/"
L+=[(hf+"THUDM/LongBench/resolve/main/data.zip","longbench.zip"),
(hf+"THUDM/LongBench-v2/resolve/main/data.json","lb2.json"),
(hf+"allenai/ZebraLogicBench/resolve/main/grid_mode/test-00000-of-00001.parquet","zebra_grid.parquet"),
(hf+"opencompass/AIME2025/resolve/main/aime2025-I.jsonl","aime25_1.jsonl"),
(hf+"opencompass/AIME2025/resolve/main/aime2025-II.jsonl","aime25_2.jsonl"),
(hf+"Quehry/HelloBench/resolve/main/test.jsonl","hello.jsonl"),
(hf+"livecodebench/code_generation_lite/resolve/main/test6.jsonl","lcb6.jsonl"),
("https://raw.githubusercontent.com/THUDM/LongWriter/main/evaluation/longbench_write.jsonl","lw_bench.jsonl")]
for url,f in L:
    if os.path.exists(D+f): continue
    try: open(D+f,"wb").write(u.urlopen(url,timeout=120).read()); print("ok",f,os.path.getsize(D+f))
    except Exception as e: print("FAIL",f,e)
