#!/bin/bash
# run194b83.sh SPEC...: step 83 (rmix83.py; the arm = the map named in the spec): bNM_00, bNE_00, bNA_00, e35_NM ... -> E-0194/b/NAME.jsonl (bNM_00 -> NM_00). smoke = all checks one after another on this GPU + chk83.py: s83_ref (rcmp78.py), s83_one, s83_m79 (mix79.py on s83_off.json), s83_off, s83_nm, s83_ne, s83_na
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; unset E194_SMAP E194_S E194_ENTRY E194_SHADOW
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194b83_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0194/A2.pt E191_CMP=A2 E191_LIN=A2U
smoke=0; [ "${1:-}" = smoke ] && { smoke=1; set -- s83_ref s83_one s83_m79 s83_off s83_nm s83_ne s83_na; }
for j in "$@"; do S=specs/$j.json; P=rmix83.py; export E194_LCHK=0; case $j in s83_ref) P=rcmp78.py;; s83_m79) P=mix79.py; S=specs/s83_off.json;; s83_*) E194_LCHK=1;; bNM_*|bNE_*|bNA_*|e35_NM|e35_NE|e35_NA) ;; *) echo "unknown $j"; exit 3;; esac
L=logs/$j.log; o=$O/${j#b}.jsonl; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/$P --spec $S --out $o > $L 2>&1 && { grep "^\[rmix83\]\|^\[rcmp194\]\|^\[lin191\]\|^\[mix70\] s" $L | cut -c1-700; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done
[ $smoke = 1 ] && { python $C/E-0194/code/chk83.py || rc=1; }; exit $rc
