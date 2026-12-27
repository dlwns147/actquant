# whyd163.sh: body for gs14cpu.sh: the cuda branch of why163.py on the CPU; how Triton brings fp32 to TF32
export E170_DM=1 E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=10 E194_COPY=0 MKL_NUM_THREADS=8
python - <<'P'
import triton,os,re
print('triton',triton.__version__);d=os.path.dirname(triton.__file__)
for f in os.listdir(d+'/_C'):
    if f.endswith('.so'): b=open(d+'/_C/'+f,'rb').read();print(f,sorted({x.decode() for x in re.findall(rb'[ -~]{0,60}tf32[ -~]{0,60}',b)})[:40])
P
python -u $C/why163.py dry 2>&1 | grep "^\[ring\|^\[why\|^why\|Error\|line\|^\[TF32\|^\[window" | cut -c1-900
