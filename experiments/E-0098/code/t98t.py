"""E-0098 exec_16: run an exec_13 / exec_14 test script on engine98t (= t98j with engine98t imported first: tf32 + vector-unpack attention,
host path; E98T=0 -> engine98j). usage: python t98t.py <script.py> <its args...>"""
import os, sys, runpy
import engine98t as ET
import engine98j as EJ
import engine98i as EI
EI.takeover()
print(f'[t98t] engine98t {ET.CFG} KVG {EJ.KVG}', flush=True)
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(script if os.path.isabs(script) else os.path.join(os.path.dirname(os.path.abspath(__file__)), script), run_name='__main__')
