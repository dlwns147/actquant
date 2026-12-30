"""mk306.py (host, python3.11 with PYTHONPATH = tasks306/rg/lib:np311:code/lcbbox): items of step 306, five published tasks beyond maths, written once before any output -> tasks306/items.json. User 12-30 17:0x: "여러가지 테스트 해서 뭘로 사용할지 제안해"
 lcb 95 LiveCodeBench v6 easy + medium | gpqa 198 GPQA-Diamond | kor 120 KOR-Bench cipher, puzzle, logic, 40 each (seeded draw), its zero-shot prompt | bbeh 120 of BBEH mini (seeded draw), its prompt | rg 120 Reasoning Gym 0.1.25, 12 families x 10, default settings, seed 306
FROZEN gate for each task on the uncompressed model (one sample, counted at 16,384 new tokens): ends >= 85 %, right 50 to 85 %, wrong among ended >= 15 %, median length 4K to 16K. Within kor, bbeh and rg parts may be told apart, a part chosen after seeing them needs fresh items.
 STAGE 2 for the tasks that pass: the same items with everything at its lowest width from the first token against uncompressed: a task is proposed only if it LOSES by that (>= 10 points right) in texts that END, i.e. it can show what an allocation keeps"""
import json,random,csv,sys;import ref306 as R;from rgload import rg
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/tasks306/';R.A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R.G='/data-store1/leesangjun/SSD/huggingface/';X=R.lcb()+R.gpqa();u=lambda q:[dict(role='user',content=q)]
import yaml;Y=yaml.safe_load(open(B+'kor/KOR-Bench-main/config/prompt/zero-shot.yaml'));J=lambda f:[json.loads(l) for l in open(B+'kor/KOR-Bench-main/data/'+f)]
for c in('cipher','puzzle','logic'):
    rule={r['idx']:r for r in J(c+'/rule.jsonl')};S=J(c+'/sample.jsonl')
    for s in sorted(random.Random(306).sample(S,40),key=lambda s:int(s['idx'])): X.append(dict(id=f"kor|{c}|{s['idx']}",task='kor',level=c,gold=dict(answer=s['answer'],rule_id=s['rule_id'],idx=s['idx']),messages=u(Y[c+'_prompt_format'][0].format(rule[s['rule_id']]['rule_content'],s['question']))))
M=json.load(open(B+'bbeh/bbeh-main/bbeh/mini/data.json'))['examples']
for i in sorted(random.Random(306).sample(range(len(M)),120)): X.append(dict(id=f'bbeh|{i}',task='bbeh',level='mini',gold=M[i]['target'],messages=u(M[i]['input']+'\n\nThink step by step, and when you provide the final answer, please use the prefix "The answer is:" without any modification, and provide the answer directly, with no formatting, no bolding, and no markup. For instance: "The answer is: 42" or "The answer is: yes". If the question is multiple choice with a single correct answer, the final answer must only be the letter corresponding to the correct answer. For example, "The answer is: (a)".')))
for f in 'bf jugs tower_of_hanoi futoshiki sudoku string_manipulation n_queens shortest_path sokoban self_reference spiral_matrix word_sorting'.split():
    d=rg.create_dataset(f,seed=306,size=10)
    for i in range(10): e=d[i];assert e['answer'] is None or d.score_answer(e['answer'],e)>=.99,(f,i);X.append(dict(id=f'rg|{f}|{i}',task='rg',level=f,gold=e['answer'],messages=u(e['question']+'\n\nPut only the final answer between <answer> and </answer>.')))
for k,x in enumerate(X): x['seed']=3060000+k
json.dump(X,open(B+'items.json','x'));import collections;print(len(X),collections.Counter(x['task'] for x in X),'longest prompt, characters',max(sum(len(m['content']) for m in x['messages']) for x in X))
