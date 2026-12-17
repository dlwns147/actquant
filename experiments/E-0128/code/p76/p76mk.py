"""p76 (container, cwd E-0128): build the plan dir: F32 (fp32 state teacher cell) + whole plans (TAG=planfile=state_bytes) via p72mk, then single-head tags (S_<j>_<h>_<w>) via p69mk.
usage: p76mk.py <outdir> <tagfile|-> [TAG=planfile=state_bytes ...]"""
import subprocess, sys
out, tf = sys.argv[1], sys.argv[2]; env = dict(__import__('os').environ)
subprocess.check_call([sys.executable, 'code72/p72mk.py', out, 'F32=x=0'] + sys.argv[3:])
if tf != '-': subprocess.check_call([sys.executable, 'code69/p69mk.py', tf, out])
