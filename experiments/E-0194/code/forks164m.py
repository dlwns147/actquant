"""forks164m.py (host, torch free): step 164 M, forks for the middle widths of single state heads on the 32 fixed texts (halves and event times of f164). Sets by agent a369: sets164m.json {"rows": {name: {"6": [x ..], "4": [..], "L": [..]}}} or rows_fit / rows_test. One event a row, KV stays at 4 bit; then the row runs to 8,192 cached tokens
  spec    f164m_NN: a text = R, F8, the rows of its half.  meta.fork = {role, h, t, set, u: [["h82", 6 | 4 | 0 = last] ..], freed, freed_block: 0}"""
import json,os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk164m as MM,forks164 as F4
F,MK,L,FAR,M8=F4.F,F4.MK,F4.L,F4.FAR,MM.M8;W2=M8.W2
def rows(x,role,h,k,S):
    p=len(x['prompt_ids']);n=F.event(p,h);r=MK.row(x,'R',L,FAR);r['meta']['fork']=dict(role=role,h=h,t=n,set='R',u=[],freed=0,freed_block=0);o=[r]
    for nm,q in [('F8',{'L':F4.E8}),*S.items()]:
        a={w:sorted(map(int,q.get(w,[]))) for w in('6','4','L')};al=sum(a.values(),[]);assert al and len(set(al))==len(al),(nm,'a head twice');e={};m=[[int(w),a[w]] for w in('6','4') if a[w]];assert all(MM.may(y,w) for w,g in m for y in g),(nm,'a width that does not serve a head',[(w,y) for w,g in m for y in g if not MM.may(y,w)][:5])
        if m: e['m']=m
        if a['L']: e['s']=[a['L']]
        f=sum(MM.c(8)-MM.c(w) for w,g in m for y in g)+sum(M8.FREE[y] for y in a['L']);y=MM.tab(x,nm,{n:e},L,FAR);d=MM.walk({n:e},p,n+130);assert M8.walk({},p,n+130)[n+1][1]-d[n+1][1]==f;y['meta']['fork']=dict(role=role,h=h,t=n,set=nm,u=[['F8',0]] if nm=='F8' else [[f'h{y_}',int(w) if w!='L' else 0] for w in('6','4','L') for y_ in a[w]],freed=f,freed_block=0);o.append(y)
    return o
def spec(f=None,write=True):
    S=f or json.load(open(os.path.join(HERE,'sets164m.json')));q=lambda role:S['rows'] if 'rows' in S else S['rows_'+role];Z=sorted(F.design(),key=lambda z:len(z[0]['prompt_ids']));A=[rows(x,role,h,k,q(role)) for x,role,h,k in Z];g=45//max(map(len,A));P=[sum(A[i:i+g],[]) for i in range(0,32,g)]
    for i,r in enumerate(P): assert len({y['rid'] for y in r})==len(r) and len(r)<=45;write and MM.write(f'f164m_{i:02d}',r)
    print(f'{len(P)} parts of {g} texts, {sum(map(len,P))} rows; with the .33 GPU-h I assume for a 45-row part (f161 .25, middle stores add about 27 ms a step): {.33*len(P):.1f} GPU-h');return P
if __name__=='__main__':
    if sys.argv[1:]==['test']: u=[y for y in range(768) if MM.may(y,6) and MM.may(y,4)];spec(dict(rows={'S.6':{'6':u[:90]},'S.4':{'4':u[:90]},'S.L':{'L':u[:90]},'mix':{'6':u[:50],'4':u[50:80],'L':u[80:100]}}),False)
    else: spec()
