"""mk114.py (host): step 114, the 128 whole texts of step 96 (exact state, right, thinking + answer, own </think>) with every token forced on the DEPLOYED path (cmp191.py: state under the plan from the prompt on, compensation, RSR, KV 3 bit): plan x constants. The only change to t96_{0,1}.json: schedule, plan, constants"""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
A=dict(HXu=('HX1017','HX1017_u2'),HXp=('HX1017','P103_HX1017'),I7=('I7','P110_I7'),G7=('G7','P110_G7'),G8=('G8','P110_G8'),A2=('A2','A2'),A2p=('A2','P103_A2'),DBu=('DB7','DB7_u2'),DBp=('DB7','P103_DB7'),U4S=('U4S','P103_U4S'))
for a,(p,c) in A.items():
    for i in(0,1):
        d=json.load(open(S+f't96_{i}.json'));r=[dict(x,sched=[[1,['rsr']]]) for x in d['rows']];assert len(r)==64;json.dump(dict(plan=p,cmp=c,rows=r),open(S+f't114_{a}_{i}.json','w'))
print(len(A)*2,'specs')
