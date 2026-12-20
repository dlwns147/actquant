cd /SSD/actquant_rloop/E-0181
for a in "opt_rtn 0 eng 1" "opt_quad 1 eng 1"; do set -- $a
  E171_OPT=$4 ENGDIR=$3 E170_DM=$2 OUTN=$1.json bash code/stages/pre.sh > out/$1.log 2>&1
  python3 -c "import json;d=json.load(open('out/$1.json'));print('$1', d['d170']['hash'], d['d170']['hash_calls'])" >> out/hash_results.txt
done
[ -d eng_pt ] && rm -rf eng_pt; cp -a eng eng_pt; cp code/var/H.py eng_pt/e126/gdn126s.py; cp code/var/H.py eng_pt/code/w3/gdn126s.py
E171_PT=1 E171_OPT=1 ENGDIR=eng_pt E170_DM=1 OUTN=pt_quad.json bash code/stages/pre.sh > out/pt_quad.log 2>&1
python3 -c "import json;d=json.load(open('out/pt_quad.json'));print('pt_quad', d['d170']['hash'], d['d170']['hash_calls'])" >> out/hash_results.txt
