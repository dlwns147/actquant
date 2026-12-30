"""mkgate322g.py KEY = mkgate322e.py + granite-4.0-h-micro (IBM, 36 Mamba-2 + 4 attention layers, no positions, another maker than NVIDIA / TII) and Falcon-H1-3B-Instruct, same rules; card gives no sampling: temperature .1 as for falc15. Main use: their OWN texts for the KL tests (user 12-31: hybrids in general)"""
import sys,mkgate322e as M
S='You are a helpful assistant. Please ensure responses are professional, accurate, and safe.'
M.C['gran']=dict(dir='ibm-granite/granite-4.0-h-micro',f=lambda u,t:f'<|start_of_role|>system<|end_of_role|>{S}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>{u}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>',stop=[100257],samp=dict(temperature=.1))
M.C['falc3']=dict(M.C['falc15'],dir='tiiuae/Falcon-H1-3B-Instruct')
M.main(sys.argv[1])
