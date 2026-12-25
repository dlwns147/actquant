"""mk100e.py end|force S59|G59...: step 100 at 6.0 MB: mk106.py's end rule and enforced end on the arms b{ARM}_{00..07} -> e35_ARM.json, d100_ARM_{i}.json (run194c0.sh)"""
import os
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk106.py')).read()
for a,b in (("bd6{a}","b{a}"),("d6{a}","{a}"),("'@d6'+a","'@'+a"),("arm85='d6'+a","arm85=a"),("d106_{a}","d100_{a}")): assert a in s,a;s=s.replace(a,b)
i=s.index('ARM=dict(');j=s.index('\n',i);s=s[:i]+"ARM=dict(S59=(('S59b','S59b'),),G59=(('G59b','G59b'),))"+s[j:]
i=s.index("if cmd=='go':");j=s.index("elif cmd=='end':");s=s[:i]+s[j+2:];assert 'd6' not in s[s.index('cmd,arms='):].replace('d6"','')
exec(compile(s,'mk100e','exec'))
