"""E-0098 exec_22: run an exec_14 / exec_15 test script on engine98x (engine98u + gdn98x class kernel for PW state rows).
usage: python t98x.py <script.py> <its args...>"""
import os, sys, runpy
import engine98x as EX
import engine98u as EU
import engine98i as EI
EI.takeover()
print(f'[t98x] engine98x {EU.INFO}', flush=True)
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
try:
    runpy.run_path(script if os.path.isabs(script) else os.path.join(os.path.dirname(os.path.abspath(__file__)), script), run_name='__main__')
finally:
    import json
    print('[t98x] STATS ' + json.dumps(EX.STATS) + ' XCMP ' + json.dumps(EX.XCMP), flush=True)
    o = os.environ.get('E98X_XCMP_OUT')
    if o: json.dump(dict(stats=EX.STATS, xcmp=EX.XCMP, info=EX.INFO), open(o, 'w'), indent=1)
