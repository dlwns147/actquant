"""Smoke test of the node-local output staging (utils/stage.py + script/stage.sh, 11-11): writes one file through staged() and
reports where it went; after the job, save/stage_check/<job>.txt must be on /home1, owned by the user, and /local-data emptied."""
import os, json
from utils.stage import staged
d = staged('save/stage_check'); os.makedirs(d, exist_ok=True)
f = os.path.join(d, f"{os.environ.get('STAGE', 'nostage').rsplit('/', 1)[-1]}.txt"); json.dump(dict(stage=os.environ.get('STAGE'), path=f, uid=os.getuid()), open(f, 'w'))
print('[stage_check] wrote', f, 'pycache disabled:', os.environ.get('PYTHONDONTWRITEBYTECODE'))
