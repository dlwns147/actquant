#!/bin/bash
# gs15-nas probe for scripts/watch.py (D-049): /SSD over 97% -> stall.
p=$(df --output=pcent /SSD 2>/dev/null | tail -1 | tr -dc 0-9)
[ -n "$p" ] && [ "$p" -gt 97 ] && echo "stall gs15 /SSD ${p}% used (over 97%): clean closed experiments"
exit 0
