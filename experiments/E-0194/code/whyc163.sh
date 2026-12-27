# whyc163.sh: body for gs14cpu.sh: why163.py on the CPU, environment of cpu163.sh
export E170_DM=1 E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=10 E194_COPY=0 MKL_NUM_THREADS=8
python -u $C/why163.py cpu 2>&1 | grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime" | cut -c1-1200
