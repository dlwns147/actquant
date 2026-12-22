#!/bin/bash
# login_cap.sh <pid>: on a login node that caps each user, put <pid> (a session's Bash shell) and all it will start into one shared slice of this
# user (kitwork.slice): 35% of the user's memory limit in all, and the cores of the user's CPU quota but one. Past the memory limit the kernel ends a
# process of the slice (`Killed`, 137), normally its largest; editors and Claude Code itself are outside it (12-22: four 1.9 GB workers of an agent
# took the user's 14 GB, the kernel re-read every program from disk without end, and every session stood still for 7 h).
# hooks/status-hook.py has Claude Code run it before every Bash command of a kit session (~30 ms); cpu_job.sh runs it before its local fallback.
# Exit 0: limited (now or already). 3: no such cap here (a GPU host, a Slurm job, a container). 1: a capped node where the limit could not be set.
p=${1:?pid}; S=kitwork.slice; U=$(id -u); C=/sys/fs/cgroup/user.slice/user-$U.slice
{ [ -e /dev/nvidia0 ] || [ -n "$SLURM_JOB_ID" ]; } && exit 3
grep -q "/$S/" "/proc/$p/cgroup" 2>/dev/null && exit 0
lim=$(cat $C/memory.high 2>/dev/null); case $lim in ''|max) lim=$(cat $C/memory.max 2>/dev/null);; esac      # the user's own limit, never the slice's
case $lim in ''|*[!0-9]*) exit 3;; esac; [ "$lim" -lt $((64 << 30)) ] || exit 3
want=$(( (lim * 35 / 100) >> 20 << 20 ))
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$U}
[ "$(cat "$C/user@$U.service/$S/memory.max" 2>/dev/null)" = $want ] ||
  timeout 2 systemctl --user set-property --runtime $S MemoryMax=$want MemorySwapMax=0 || exit 1
timeout 2 busctl --user --quiet call org.freedesktop.systemd1 /org/freedesktop/systemd1 org.freedesktop.systemd1.Manager StartTransientUnit \
  "ssa(sv)a(sa(sv))" "kit-$p-$RANDOM$RANDOM.scope" fail 3 PIDs au 1 "$p" Slice s $S OOMPolicy s continue 0 || exit 1
for _ in {1..50}; do grep -q "/$S/" "/proc/$p/cgroup" && break; sleep 0.01; done
grep -q "/$S/" "/proc/$p/cgroup" || exit 1
read -r q per < $C/cpu.max 2>/dev/null                 # the cpu controller is not given to user units: the same few cores for all of the slice instead
case ${q:-max} in max) ;; *) k=$(( q / per - 1 )); [ $k -ge 1 ] || k=1; n=$(nproc --all); [ $k -lt "$n" ] && { a=$(( U * k % (n - k + 1) )); taskset -pc $a-$((a + k - 1)) "$p" > /dev/null; };; esac
exit 0
