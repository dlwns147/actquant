#!/bin/bash
# alloc368.sh SCRIPT ARGS (host, CPU): python with torch (tf4cpu) and cvxpy 1.9.4 (sbx), both Python 3.11, read only
V=/login2-data/leesangjun/venvs; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; C=$(cd "$(dirname "$0")" && pwd); s=$1; shift
exec $V/tf4cpu/bin/python -c "import sys,runpy;sys.path.insert(0,'$V/sbx/lib/python3.11/site-packages');sys.argv=sys.argv[1:];sys.path.insert(0,'$C');runpy.run_path(sys.argv[0],run_name='__main__')" $C/$s "$@"
