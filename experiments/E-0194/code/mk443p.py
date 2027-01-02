"""mk443p.py [write] (host; step 443, control asked by p221 and k114, owed 108). FROZEN 2027-01-02 19:1x, before any output of Gs, Gr, Ch, Cc was read
 Gp  once in 9 on 691 heads, every write on 77 drawn at random (seed 443): as many in each layer as the slowest 77 have there, none of the slowest 77. Same cell, seeds, slots as Gs
Why: by plain interpolation between the two uniform rules Gs gives +3.33 over Og and +2.96 over Gr, both past the bars, with no head identity at all (p221)
Reading (read443p.py): identity HELPS if Gs - Gp has lower end > 0; only the SHARE of heads counts if Gs passes mk443.py and Gs - Gp holds 0: then no rule a head is claimed, and the 8K stage asks about the share, not about which heads; Gp - Gs lower end > 0: the slow-head reason is wrong here
Second stage (mk443u.py), added: the heads were chosen on texts of 72 of its 200 items (no labels): right is told for the 128 untouched items apart, and NOT WORSE must hold there (lower end > -3) before transfer is said"""
import json,sys,numpy as np
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';S=json.load(open(P+'q179kr6Gr.json'))['rows'][0]['meta']['wf'];assert len(S)==77;g=np.random.default_rng(443);s=set(S);K=[]
for l in range(24):
    k=sum(h//32==l for h in S);b=[h for h in range(32*l,32*l+32) if h not in s];assert len(b)>=k,(l,k);K+=g.choice(b,k,replace=False).tolist()
W=sorted(set(range(768))-set(K));assert len(W)==691 and not s&set(K);D=json.load(open(P+'q179kr6Gs.json'));print('a layer',np.bincount(np.array(S)//32,minlength=24).tolist())
for y in D['rows']: assert y['rid'].endswith('79kr6Gs');y['rid']=y['rid'][:-2]+'Gp';y['meta'].update(wf=[int(x) for x in W],arm='d79kr6Gp',by='step 443 control: every write on 77 random heads')
if 'write' in sys.argv: json.dump(D,open(P+'q179kr6Gp.json','x'))
