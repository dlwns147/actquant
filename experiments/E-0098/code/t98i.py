"""E-0098 exec_13: run an exec_10 / exec_11 test script (test98f.py / test98g.py) on engine98i: imports engine98i first, routes
engine98f.build / engine98g.build to engine98i.build, then runs the script unchanged. usage: python t98i.py <script.py> <its args...>"""
import os, sys, runpy
import engine98i as EI
EI.takeover()
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(script if os.path.isabs(script) else os.path.join(os.path.dirname(os.path.abspath(__file__)), script), run_name='__main__')
