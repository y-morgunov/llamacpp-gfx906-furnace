#!/bin/bash
# memory for repacked experts in huge pages next to the cards that read them; the server fills <dir>/store and checks it at the next start
#   expert-store.sh up <dir> <bytes> <bytes on NUMA node 0>
#   expert-store.sh down <dir>
set -e
S=$2; F=$S/store; ALL=$3; N0=$4
case "$1" in
down)
    if mountpoint -q "$S"; then umount "$S"; fi ;;
up)
    [ -n "$N0" ] && [ "$N0" -lt "$ALL" ] || { echo "usage: $0 up <dir> <bytes> <bytes on NUMA node 0>"; exit 1; }
    if mountpoint -q "$S"; then
        [ "$(stat -c %s "$F" 2>/dev/null)" = "$ALL" ] && exit 0
        umount "$S"
    fi
    mkdir -p "$S"
    echo 1 > /proc/sys/vm/drop_caches
    echo 1 > /proc/sys/vm/compact_memory
    mount -t tmpfs -o size=$((ALL + (64 << 20))),mode=700,huge=always,noswap tmpfs "$S"
    { numactl --membind=0 fallocate -o 0 -l "$N0" "$F" && numactl --membind=1 fallocate -o "$N0" -l $((ALL - N0)) "$F"; } || { umount "$S"; exit 1; } ;;
*)
    echo "usage: $0 up|down <dir> ..."; exit 1 ;;
esac
