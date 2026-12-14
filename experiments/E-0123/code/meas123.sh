# E-0123 p2 measurement (non-verdict development requests): meas123.sh <M MB> <N requests> ; runs the twin (rebuild off) and the rebuild arm at the same load, same prompts / seeds.
# kv PK, state SPK (compact GGA@4+PW state), cap 16,384, max-seqs 64 (all N concurrent), sync scheduling in both arms.
M=$1; N=${2:-64}; mkdir -p logs meas items
python3 - <<P
import json; x = json.load(open('items/dev123.json'))[:$N]; json.dump([i['id'] for i in x], open('items/ids$N.json', 'w'))
P
for ARM in twin rebuild; do
  RB=0; [ $ARM = rebuild ] && RB=1
  python -u code/run123.py --kv PK --state SPK --mb $M --items items/dev123.json --ids-file items/ids$N.json --k 0 --cap 16384 --max-seqs $N --util 0.7 --res code/reservation.json \
     --rebuild $RB --verify 0 --sync 1 ${EXTRA:---seg 64 --hg 8} --out meas/m$M --tag $ARM-$N > logs/meas_${ARM}_${M}_$N.log 2>&1; echo "M $M arm $ARM rc $?"
done
python3 code/ana123.py meas/m$M $N
