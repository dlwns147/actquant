"""mpairs.py (host): p46's test: discordant HC / A2u hard maths, both forced, right value in neither thinking: both texts blind to the plan -> consult folder; key kept OUTSIDE the folder"""
import sys,os,random
h=os.path.dirname(os.path.abspath(__file__));exec(open(h+'/mread.py').read().split('for x,y in((')[0])
full={a:{i:nz(th[a][i]) for i in ok[a]} for a in('HC','A2u')};O='process/consults/1226-0155-mathpairs/'
bf=[i for i in ok['HC'] if i in D['HC'] and i in D['A2u'] and ok['HC'][i]!=ok['A2u'][i]]
for nm,S in(('last 3000',last),('full',full)): print(nm,'neither: only HC',sum(ok['HC'][i] and gold[i] not in S['HC'][i] and gold[i] not in S['A2u'][i] for i in bf),'only A2u',sum(ok['A2u'][i] and gold[i] not in S['HC'][i] and gold[i] not in S['A2u'][i] for i in bf))
P=[i for i in bf if gold[i] not in last['HC'][i] and gold[i] not in last['A2u'][i]]
SP={x['group']:x for m in range(4) for x in json.load(open(A+f'E-0191/specs/fz8_D_m{m}.json'))['rows']}
r=random.Random(46);key={};r.shuffle(P)
for n,i in enumerate(P):
    ab=['HC','A2u'];r.shuffle(ab);key[f'{n:02d}']=dict(id=i,A=ab[0],B=ab[1],right='HC' if ok['HC'][i] else 'A2u');q=T.decode(SP[i]['prompt_ids'],skip_special_tokens=True)
    open(O+f'pair_{n:02d}.md','w').write('# Problem\n'+q+'\n\n# Right answer\n'+str(R['HC'][i]['gold'])+'\n\n# TEXT A\n'+th[ab[0]][i]+'\n\n# TEXT B\n'+th[ab[1]][i]+'\n')
json.dump(key,open(h+'/../mpairs_key.json','w'));print(len(P))
