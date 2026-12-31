"""setcheck.py SPEC.. (host): holds specs q179<class><cap><arm><i> against ../settings.json and, row for row, against arm X's (items, prompts, seeds, cap). Exit 1 names every difference. Called by send.sh before a run is sent"""
import json,sys,os,re
H=os.path.dirname(os.path.abspath(__file__));SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';C=json.load(open(H+'/../settings.json'));L=lambda n:json.load(open(SP+n+'.json'));bad=0
c=lambda b:{8:19008,6:14912,4:10816,3:8768,2:7488}[b]      # bytes of one head, write queue (PW) of 8 in it: (14,598,240 - 96) / 768 ..
for n in sys.argv[1:]:
    e=[];k=re.fullmatch(r'q179([abc])(50|60|70|80)([A-Z])([01])',n)
    if not k or k[3]=='G' or k[3] not in C['arms']:      # G: user 01-01, measured no more
        print(n,'REFUSED: not a settled arm / cap',C['not_run']);bad=1;continue
    d=L(n);x=L(f'q179{k[1]}{k[2]}X{k[4]}');a=C['arms'][k[3]];A=C['all'];M=d['rows'][0]['meta']
    for f,v in(('driver',a['driver']),('cmp',a['cmp']),('codec',a['codec']),('kv2',A['kv2']),('kvsign',A['kvsign']),('uni',None)):
        if d.get(f)!=v: e.append((f,d.get(f),'settled',v))
    if len(d['rows'])!=200: e.append(('rows',len(d['rows'])))
    by=M.get('state') or d.get('ledger_state') or d.get('ub')
    w=[8]*768 if k[3] in 'XN' else {**json.load(open(H+'/wid214.json')),**json.load(open(H+'/wid212.json')),**json.load(open(H+'/wid196.json')),**json.load(open(H+'/wid179g.json'))}[d['plan']]
    if by!=96+sum(map(c,w)): e.append(('state bytes are not those of its widths WITH the PW queue',by,96+sum(map(c,w))))
    if a['driver']=='joint214':      # A, H, I (step 214): the plan's own bytes everywhere, the arm's mean width, blocks from cap and state, KV side of arm N
        S=96+sum(map(c,w));y={r['rid'].split('_')[0]:r for r in L(f'q179{k[1]}{k[2]}N{k[4]}')['rows']}
        if d['plan']!=a['plan'] or sum(w)>768*a['mean_bits']: e.append(('plan',d['plan'],sum(w)))
        if {d['pb'],d['ledger_state'],d['real']}|{r['meta'].get('state') for r in d['rows']}!={S}: e.append(('state bytes differ between head and rows',S))
        z=[r['rid'] for r in d['rows'] if r['meta']['pmk']!=dict(y[r['rid'].split('_')[0]]['meta']['pmk'],nb=(r['meta']['M']-S-4194304-32768)//589824) or r['meta']['j']!='PMK']
        if z: e.append(('KV side is not arm N\'s, or blocks not those of cap and state',z[:3]))
    q={r['rid'].split('_')[0]:r for r in x['rows']}
    for r in d['rows']:
        o=q.get(r['rid'].split('_')[0]);m=r['meta']
        if o is None: e.append(('item not in X',r['rid']));break
        z=[f for f in('prompt_ids','seed') if r.get(f)!=o.get(f)]+[f for f in('M','item') if m.get(f)!=o['meta'].get(f)]+(['forgetting '+str(m.get('res'))] if m.get('res')!='NONE' else [])
        if z: e.append((r['rid'],z));break
    print(n,'SETTINGS OK' if not e else f'REFUSED {e}');bad|=bool(e)
sys.exit(bad)
