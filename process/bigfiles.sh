#!/bin/bash
# sizes of files >= 50 MB under our asset folders, by kind (read only)
cd /data-store1/leesangjun/SSD/SJ/actquant_rloop; ls -d E-* | xargs -P 6 -I{} find {} -xdev -type f -size +50M -printf '%s\t%p\n' 2>/dev/null | python3 -I -c "
import sys,re,collections
c=collections.defaultdict(lambda:[0,0,set()])
for l in sys.stdin:
    m=re.match(r'(\d+)\t(E-.*)$',l)
    if m: q=m[2].split('/'); k=re.sub(r'\d+','#',q[-1]); c[k][0]+=int(m[1]); c[k][1]+=1; c[k][2].add('/'.join(q[:-1][:3]))
print('total GB',round(sum(v[0] for v in c.values())/1e9,1))
for k,v in sorted(c.items(),key=lambda x:-x[1][0])[:30]: print(round(v[0]/1e9,1),v[1],k,sorted(v[2])[:4])"
