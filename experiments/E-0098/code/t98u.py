"""E-0098 exec_19: run an exec_14 / exec_15 test script on engine98u (engine98t attention + host path, engine98k fused state codec,
no SO scratch). usage: python t98u.py <script.py> <its args...>"""
import os, sys, runpy
import engine98u as EU
import engine98i as EI
EI.takeover()
print(f'[t98u] engine98u {EU.INFO}', flush=True)
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(script if os.path.isabs(script) else os.path.join(os.path.dirname(os.path.abspath(__file__)), script), run_name='__main__')
