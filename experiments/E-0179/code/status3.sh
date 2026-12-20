cd /SSD/actquant_rloop/E-0179
echo "done=$(ls rep3/t*_L23.npz 2>/dev/null | wc -l) fails=$(grep -l FAIL logs/s4_run_t*.log 2>/dev/null | tr "\n" " ")"
