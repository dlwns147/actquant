# mkeng181.sh NAME VARFILE(relative to code/) : eng_NAME = copy of eng with the variant kernel
cd /SSD/actquant_rloop/E-0181; rm -rf eng_$1; cp -a eng eng_$1; cp code/$2 eng_$1/e126/gdn126s.py; cp code/$2 eng_$1/code/w3/gdn126s.py; rm -rf eng_$1/e126/__pycache__; echo made eng_$1
