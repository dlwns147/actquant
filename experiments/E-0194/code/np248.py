"""np248.py (host): the unparsable answers of step 248 (z) and 246 (y), N8 .60: the parser's complaint, where, tokens after </think>, whether the grid read leniently is right"""
import json,re,collections
s=open('read245.py').read();i=s.index('K={};G={}');exec(s[:i])
for c in 'yz':
    C=collections.Counter();ex=[];pos=[]
    for z in '01':
        E={x['rid']:x for x in json.load(open(SP+f'q179c50V_{c}b60{z}.json'))['rows']}
        for l in open(B+f'q179c50V_{c}b60{z}.jsonl'):
            x=json.loads(l);m=E[x['rid']]['meta']
            if m['task']!='zebra': continue
            gd=m['gold'];gd=eval(gd) if isinstance(gd,str) else gd
            if kind(x,gd)!='noparse': continue
            t=T.decode(x['gen'][x['gen'].index(TE)+1:]);a,b=t.find('{'),t.rfind('}');body=t[a:b+1];why='parses, no key solution';p=None
            try: json.loads(body)
            except Exception as e: why=e.msg if hasattr(e,'msg') else str(e);p=getattr(e,'pos',None)
            fix=re.sub(r'"\s*\n?\s*"solution"','","solution"',body);ok=False
            try:
                y=dict(x);j=json.loads(fix)['solution'];w={f'house {r[0]}':{k.lower():v.lower() for k,v in zip(gd['header'][1:],r[1:])} for r in gd['rows']};ok={k.lower():{q.lower():str(v).lower() for q,v in u.items()} for k,u in j.items()}==w
            except Exception: pass
            C[why,'right once the comma is put in' if ok else 'not']+=1;ex.append((x['rid'],why,body[max(0,(p or 0)-90):(p or 0)+60] if p is not None else t[:250]));
            if p is not None: pos.append(len(T.encode(body[:p]).ids))
    print('==',c,dict(C));print('tokens from "{" to the fault',sorted(pos))
    for e in ex[:7]: print(e)
