"""Node-local staging of job outputs (user 11-11). The cluster jobs run in a root docker container, so every file they wrote under
the /home1 mount (/NAS/SJ inside the container) was owned by root, and every write went straight to the NFS home. The wrappers in
sbatch/actquant now pass STAGE=/local-data/leesangjun/<container> into the container; an output path under /NAS/SJ is redirected to
<STAGE>/out/<same relative path>, seeded with what is already on /NAS/SJ so resume / append logic sees the earlier rows. The host
side (script/stage.sh, started by the wrapper and finished by script/cleanup.sh) chowns the stage to the user and rsyncs it back
to /home1 every 10 minutes and at the end. Without STAGE (login node, tests) paths are returned unchanged."""
import os
import shutil

NAS = '/NAS/SJ'


def staged(path):
    """The path an output file or directory should be written to in this job (see the module docstring)."""
    st = os.environ.get('STAGE')
    if not st or not path:
        return path
    ap = os.path.abspath(path)
    if not ap.startswith(NAS + '/'):
        return path
    dst = os.path.join(st, 'out', os.path.relpath(ap, NAS))
    if not os.path.exists(dst) and os.path.exists(ap):
        if os.path.isdir(ap):
            shutil.copytree(ap, dst, symlinks=True)
        else:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(ap, dst)
    return dst
