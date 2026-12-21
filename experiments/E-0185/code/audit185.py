"""audit185.py OUT.txt SCRIPT ARGS...: run SCRIPT with an audit hook that records every path under /SSD opened or listed (for the gs14 asset copy)."""
import sys, os, runpy
out = sys.argv[1]; seen = set()
def hook(ev, args):
    if ev in ('open', 'os.listdir', 'os.scandir', 'os.stat') and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        if p.startswith('/SSD/') and p not in seen:
            seen.add(p)
            with open(out, 'a') as f: f.write(p + '\n')
sys.addaudithook(hook)
sys.argv = sys.argv[2:]; sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name='__main__')
