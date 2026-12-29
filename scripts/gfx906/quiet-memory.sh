#!/bin/bash
# quiet-memory.sh [restore]: the kernel leaves pinned pages where they are. amdgpu stops all queues of a process for every page that moves
set -e
T=/sys/kernel/mm/transparent_hugepage
if [ "$1" = restore ]; then # defaults of Ubuntu
    sysctl -w kernel.numa_balancing=1 vm.compaction_proactiveness=20 vm.compact_unevictable_allowed=1 vm.swappiness=60
    echo madvise > $T/defrag
    echo 1 > $T/khugepaged/defrag
    exit 0
fi
sysctl -w kernel.numa_balancing=0 vm.compaction_proactiveness=0 vm.compact_unevictable_allowed=0 vm.swappiness=1
echo never > $T/defrag
echo 0 > $T/khugepaged/defrag
