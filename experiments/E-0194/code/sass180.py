"""sass180.py NAME..: length and instruction mix of every loop (backward branch) in /tmp/l180/NAME.cubin"""
import re,sys,subprocess,collections
for n in sys.argv[1:]:
    t=subprocess.run(['nvdisasm','-c',f'/tmp/l180/{n}.cubin'],capture_output=True,text=True).stdout.splitlines();L={};I=[]
    for l in t:
        m=re.match(r'\s*(\.L_x_\d+):',l)
        if m: L[m[1]]=len(I)
        m=re.search(r'/\*[0-9a-f]{4,}\*/\s+(.*?);',l)
        if m: I.append(m[1])
    for i,x in enumerate(I):
        m=re.search(r'BRA.*(\.L_x_\d+)',x)
        if m and m[1] in L and i-L[m[1]]>20:
            b=I[L[m[1]]:i+1];c=collections.Counter(re.sub(r'^@!?U?P\d+ ','',y).split()[0].split('.')[0] for y in b);print(n,'loop',len(b),dict(c.most_common(16)))
    print(n,'total',len(I))
