#!/bin/bash
# login_cap.sh <pid>: on a login node that caps each user, put <pid> (a session's Bash shell) and all it will start into one shared slice of this
# user (kitwork.slice): of the user's memory limit what the rest leaves, at most 35%, set anew at every command, and the cores of the user's CPU quota but one. Past the memory limit the kernel ends a
# process of the slice (`Killed`, 137), normally its largest; editors and Claude Code itself are outside it (12-22: four 1.9 GB workers of an agent
# took the user's 14 GB, the kernel re-read every program from disk without end, and every session stood still for 7 h; 01-02: 35% given whatever else was open, a reading of 3.4 GB beside 10 GB of editors did the same for 2 h).
# hooks/status-hook.py has Claude Code run it before every Bash command of a kit session (~30 ms); cpu_job.sh runs it before its local fallback.
# login_cap.sh --renew: the limit alone, every 30 s by the sessions' watchers (hooks/status-hook.py): an editor that grows beside a long run takes its room back, the run is ended.
# login_cap.sh --outside: the bytes held outside the slice (editors, Claude Code), for the hourly check (hourly.py windows). Who calls it: every Bash command of a session, every model call (kit.sh slot, partner.py: cron starts them too, 01-02), cpu_job.sh. The hourly check itself stays outside: ended between `git add` and its commit, every later check would skip the records.
# Exit 0: limited (now or already). 3: no such cap here (a GPU host, a Slurm job, a container). 1: a capped node where the limit could not be set.
p=${1:?pid}; S=${KIT_SLICE:-kitwork.slice}; U=$(id -u); C=${KIT_CG:-/sys/fs/cgroup/user.slice/user-$U.slice}
{ [ -e /dev/nvidia0 ] || [ -n "$SLURM_JOB_ID" ]; } && exit 3
lim=$(cat $C/memory.high 2>/dev/null); case $lim in ''|max) lim=$(cat $C/memory.max 2>/dev/null);; esac      # the user's own limit, never the slice's
case $lim in ''|*[!0-9]*) exit 3;; esac; [ "$lim" -lt $((64 << 30)) ] || exit 3
# What is open outside the slice comes first (editors, Claude Code; page cache not counted), and 2.5 GB stay free for the programs' own pages; never under 1 GB (git, ssh and the run followers live in it; 01-02: a floor of 2 GB beside 12 GB of editors left no page for the programs, while 0.8 GB of them was enough), never over the 35 %, in steps of 256 MB.
held() { awk '$1=="anon"||$1=="shmem"||$1=="kernel"{s+=$2} END{printf "%.0f", s}' "$1/memory.stat" 2>/dev/null; }
all=$(held "$C"); kit=$(held "$C/user@$U.service/$S"); want=$(( lim * 35 / 100 )); room=$(( lim - ${all:-0} + ${kit:-0} - (5 << 29) ))
[ "$room" -lt "$want" ] && want=$room; [ "$want" -lt $((1 << 30)) ] && want=$((1 << 30)); want=$(( want >> 28 << 28 ))
[ "$p" = --limit ] && { echo "$want"; exit 0; }
[ "$p" = --outside ] && { echo $(( ${all:-0} - ${kit:-0} )); exit 0; }
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$U}
now=$(cat "$C/user@$U.service/$S/memory.max" 2>/dev/null)
[ "$p" = --renew ] && [ -z "$now" ] && exit 0                                   # nothing of the kit runs
[ "$now" = $want ] || timeout 2 systemctl --user set-property --runtime $S MemoryMax=$want MemorySwapMax=0 ||
  case $now in ''|max) exit 1;; esac                                            # a limit from before holds: the command still goes under it
[ "$p" = --renew ] && exit 0
grep -q "/$S/" "/proc/$p/cgroup" 2>/dev/null && exit 0
timeout 2 busctl --user --quiet call org.freedesktop.systemd1 /org/freedesktop/systemd1 org.freedesktop.systemd1.Manager StartTransientUnit \
  "ssa(sv)a(sa(sv))" "kit-$p-$RANDOM$RANDOM.scope" fail 3 PIDs au 1 "$p" Slice s $S OOMPolicy s continue 0 || exit 1
for _ in {1..50}; do grep -q "/$S/" "/proc/$p/cgroup" && break; sleep 0.01; done
grep -q "/$S/" "/proc/$p/cgroup" || exit 1
read -r q per < $C/cpu.max 2>/dev/null                 # the cpu controller is not given to user units: the same few cores for all of the slice instead
case ${q:-max} in max) ;; *) k=$(( q / per - 1 )); [ $k -ge 1 ] || k=1; n=$(nproc --all); [ $k -lt "$n" ] && { a=$(( U * k % (n - k + 1) )); taskset -pc $a-$((a + k - 1)) "$p" > /dev/null; };; esac
exit 0
