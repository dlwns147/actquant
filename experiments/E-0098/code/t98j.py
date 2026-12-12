"""E-0098 exec_14: run an exec_10..13 test / probe script on engine98j (KV group E98_KVG): imports engine98j first (it imports engine98i and
switches the KV group), routes engine98f.build / engine98g.build to engine98i.build (patched by engine98j), then runs the script unchanged.
Scripts that import engine98i (acc13 new, prof13 new, packed98i) get the patched module. usage: python t98j.py <script.py> <its args...>"""
import os, sys, runpy
import engine98j as EJ
import engine98i as EI
EI.takeover()
print(f'[t98j] engine98j KVG {EJ.KVG}', flush=True)
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(script if os.path.isabs(script) else os.path.join(os.path.dirname(os.path.abspath(__file__)), script), run_name='__main__')
