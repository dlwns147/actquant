#!/bin/bash
# park1.sh FILE: one of our own finished files of /data-store1/.../actquant_rloop to the parking disk: copy, compare, then a link in its place
f=$1; R=/data-store1/leesangjun/SSD/SJ/actquant_rloop; T=/login2-data/leesangjun/SJ/actquant_rloop_parked${f#$R}; [[ $f == $R/* && -f $f && ! -L $f ]] || exit 1
mkdir -p "$(dirname "$T")"; cp -p "$f" "$T" && cmp -s "$f" "$T" && rm -- "$f" && ln -s "$T" "$f" && echo ok
