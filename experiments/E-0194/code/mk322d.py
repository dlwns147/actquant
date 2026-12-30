"""mk322d.py KEY MODEL_DIR HF_DIR (host): step 322 c, REAL gradual queues on the 8 unseen texts of set C, T 4,096 given tokens, cap .50 of the memory of (8-bit state + queue, KV 4 bit, 128 exact tokens) at prompt + 4,096. Prices = mean over sets A and B (16 texts, 8 draws each)
ARMS (one codec in all: state once in 9 writes with FP8 slots, nearest; KV min / max 128, signs + Hadamard)
  exact | J one queue over state heads and KV heads by damage a byte | S J's state cuts alone (KV exact) | K J's KV cuts alone (state exact) | H J with state heads and KV heads shuffled | J4, Jq KV price x 4, x 1/4
  PF PM-KVQ 4 > 3 > 2 on the GGA+PW state with the MOST bits that still hold all 4,096 tokens with KV at 2 bit (by ledger, text by text); GS the same state with KV 2 bit from the start = GGA+PW + KV fixed split filling the cap (static)
  P8 PM-KVQ 4 > 3 > 2 (equal share a layer) on a fixed 8-bit state | P4, P5, P6 the same on a fixed GGA+PW state of mean 4, 5, 6 bit
RULES, written 12-31 03:15 before any price or queue was read (round i19 where marked *)
  1* interaction: |J - (S + K)| / J <= .10 on summed KL over J's reach
  2* J / PF <= .90 with the interval over texts below 1, summed KL over ALL 4,096 tokens, all 8 texts (REVISED 12-31 03:2x on p162, still before any price or queue was read: against P8, P6 .. a lead would mix choice with reach; P8 holds no text on Nemotron). J / GS likewise = the static rival. P8, P4, P5, P6 told to the shorter reach with their reaches, no word
     Counters and puzzles told apart; only puzzles passed the answer gate
  3* J4 or Jq better than J by >= 10 % with the interval off 1 = wrong rate between the memories
  4  control: H / J with its interval; not above 1 = the ranking adds nothing there
  The rivals use OUR fold-once codec, which favours them; a lead is the choice's, not the codec's. KL on given texts, not answers
SPECS rq322_KEY_{0..7}, one text each; reaches in ../plan322_KEY.json"""
import json,sys,numpy as np,sol322b as S
D=S.D;key,m,hf=sys.argv[1:4];I=json.load(open(f'../info322_{key}.json'));g=S.geo(hf);s,k,c=(x.mean(0) for x in S.rates([f'pr322b_{key}_{i}' for i in range(4)]));X={r['rid']:r for r in json.load(open(D+f'E-0191/specs/gate322_{key}.json'))['rows']};O={q['rid']:q['gen'] for q in map(json.loads,open(D+f'E-0194/b/gate322_{key}.jsonl'))};Q={f:S.queue(g,s,k,f) for f in(1.,4.,.25)};R={};rng=np.random.default_rng(3)
W={'P8':np.full((g['L'],g['H']),8),**{f'P{b}':S.gga(g,c,b) for b in(4,5,6)}}
for i,t in enumerate(I['C']):
    P=len(X[t]['prompt_ids']);T=min(4096,len(O[t]));cap=.5*S.full(g,P+T);w=S.gga(g,c,0,cap-g['win']-(P+T)//128*g['A']*g['Hk']*sum(g['kb'][2]));p={'PF':S.plan(g,Q[1.],P,T,cap,w,True),'GS':dict(S.plan(g,Q[1.],P,T,cap,w,True),kv=[[a,r,h,2] for a in range(g['A']) for r in(0,1) for h in range(g['Hk'])],ev=[]),'J':S.plan(g,Q[1.],P,T,cap),'H':S.plan(g,S.shuffle(g,Q[1.],rng),P,T,cap),'J4':S.plan(g,Q[4.],P,T,cap),'Jq':S.plan(g,Q[.25],P,T,cap),**{a:S.plan(g,Q[1.],P,T,cap,w_,True) for a,w_ in W.items()}};J=p['J'];p['S']=dict(J,kv=[],ev=[e for e in J['ev'] if e[1]=='s']);p['K']=dict(J,state=[],ev=[e for e in J['ev'] if e[1]=='k'])
    R[t]={a:dict(reach=q['reach'],end=q['end'],start_s={b:sum(x[2]==b for x in q['state']) for b in S.SW}) for a,q in p.items()};print(t,P,T,{a:q['reach'] for a,q in p.items()},'J end',J['end'],'J at token 0',R[t]['J']['start_s'],'PF state',{b:int((w==b).sum()) for b in S.SW});assert R[t]['PF']['reach']==T
    with open(D+f'E-0191/specs/rq322_{key}_{i}.json','x') as f: json.dump(dict(model='/dev/shm/aqrl_hyb/'+m,T=T,arms=[dict(name='exact')]+[dict(name=a,**{z:p[a][z] for z in('state','kv','ev')}) for a in('J','S','K','H','J4','Jq','PF','GS','P8','P4','P5','P6')],rows=[dict(rid=t,prompt_ids=X[t]['prompt_ids'],gen=O[t][:T])]),f)
json.dump(R,open(f'../plan322_{key}.json','x'))
