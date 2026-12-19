cd /SSD/actquant_rloop/E-0171
[ -d eng_pt ] || cp -a eng eng_pt
cp code/var/H.py eng_pt/e126/gdn126s.py; cp code/var/H.py eng_pt/code/w3/gdn126s.py
E171_PT=1 ENGDIR=eng_pt E171_OPT=1 E170_DM=1 OUTN=pt_dm1.json CUDA_VISIBLE_DEVICES=0 bash code/stages/pre.sh > out/pt_dm1.log 2>&1
python3 -c "import json;d=json.load(open('out/pt_dm1.json'));print(d['d170']['hash'], d['d170']['hash_calls'], round(d['sec'],1))"
