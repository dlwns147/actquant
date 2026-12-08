# Kit issues not yet sent (issue.py hangs in this container)

## packet.py crashes on a symlink to a directory (12-09)
scripts/packet.py crashes (IsADirectoryError in shutil.copy2) when a folder it copies contains a symlink to a directory
(experiments/E/results/smoke/obj_v2/menu -> ../../menu, a symlink the executor made to reuse outputs). Evidence: two
launch-check packets for one experiment failed at build() line 64 until each symlink name was passed with --exclude.
Smallest fix: in build(), for a symlink that resolves to a directory, either copy the tree (copytree of the resolved
path, under the size limits) or skip it and print "skipped symlinked dir <path>"; never crash.
