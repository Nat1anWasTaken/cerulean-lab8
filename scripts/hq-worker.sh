#!/usr/bin/env bash
# Start one HyperQueue worker on this node. scripts/hq-pool.sbatch runs it once per node
# with srun; it is not meant to be run by hand.
#
# The worker tells the HQ server (hq-server.service on 25a-lgn01) which CPUs, GPUs and
# how much memory this node offers, then runs the tasks the server hands it. HQ does not
# detect which CPUs are local to which GPU, so this script works that out from sysfs and
# passes it in as resource groups (one group per NUMA node) plus a coupling between the
# CPU and GPU groups. A task submitted with `compact!` requests (scripts/hq-submit-train.sh)
# then gets its CPUs from the NUMA node its GPUs hang off, and `--pin taskset` holds it there.
#
# Billing: the worker exits after $HQ_IDLE_TIMEOUT (default 10m) without a task, or as soon
# as it loses the server, and the pool job ends with it
set -euo pipefail

case "$(uname -m)" in
    x86_64) arch=x64 ;;
    aarch64) arch=arm64 ;;
    *) echo "no hq build for $(uname -m)" >&2; exit 1 ;;
esac
hq=$HOME/.local/opt/hyperqueue/v0.27.0/$arch/hq
export HQ_SERVER_DIR=${HQ_SERVER_DIR:-$HOME/.local/var/hq/server}

# "6-9,26,30-31" -> one number per line
expand() {
    local IFS=, part
    for part in $1; do
        if [[ $part == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
    done
}

# CPUs this Slurm step may run on (its cgroup cpuset), as a lookup table
declare -A allowed
for cpu in $(expand "$(taskset -cp $$ | awk -F': ' '{print $2}')"); do allowed[$cpu]=1; done

# Group the allowed CPUs and the step's GPUs by NUMA node
declare -A numa_cpus numa_gpus
for node_dir in /sys/devices/system/node/node[0-9]*; do
    node=${node_dir##*node}
    for cpu in $(expand "$(cat "$node_dir/cpulist")"); do
        [[ -n ${allowed[$cpu]:-} ]] && numa_cpus[$node]+="${numa_cpus[$node]:+,}$cpu"
    done
done
# Slurm sets CUDA_VISIBLE_DEVICES to the step's GPUs; inside the job's device cgroup
# nvidia-smi numbers them the same way. "00000000:3A:00.0" is 0000:3a:00.0 in sysfs
while IFS=', ' read -r index bus_id; do
    sysfs_id=$(echo "${bus_id: -12}" | tr 'A-F' 'a-f')
    node=$(cat "/sys/bus/pci/devices/$sysfs_id/numa_node")
    numa_gpus[$node]+="${numa_gpus[$node]:+,}$index"
done < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")

# Couple only when every NUMA node with GPUs also has CPUs for them (12 per GPU, the
# cluster's limit). Otherwise, e.g. a partial node whose CPUs all sit on one NUMA node,
# strict requests could never place a task on the other node's GPUs, so offer flat pools
cpus_per_gpu=12
balanced=1
for node in "${!numa_gpus[@]}"; do
    n_gpus=$(tr ',' '\n' <<<"${numa_gpus[$node]}" | wc -l)
    n_cpus=$(tr ',' '\n' <<<"${numa_cpus[$node]:-}" | grep -c . || true)
    (( n_cpus >= n_gpus * cpus_per_gpu )) || balanced=0
done

args=(--detect-resources none --idle-timeout "${HQ_IDLE_TIMEOUT:-10m}" --on-server-lost stop)
if (( balanced )) && (( ${#numa_gpus[@]} > 1 )); then
    cpu_groups=() gpu_groups=() coupling=()
    i=0
    for node in $(printf '%s\n' "${!numa_gpus[@]}" | sort -n); do
        cpu_groups+=("[${numa_cpus[$node]}]")
        gpu_groups+=("[${numa_gpus[$node]}]")
        coupling+=("cpus[$i]:gpus/nvidia[$i]")
        i=$((i + 1))
    done
    args+=(--cpus "[$(IFS=,; echo "${cpu_groups[*]}")]")
    args+=(--resource "gpus/nvidia=[$(IFS=,; echo "${gpu_groups[*]}")]")
    args+=(--coupling "$(IFS=,; echo "${coupling[*]}")")
else
    echo "$(hostname): GPUs and CPUs do not split evenly over NUMA nodes, not coupling them"
    args+=(--cpus "[$(printf '%s\n' "${!allowed[@]}" | sort -n | paste -sd,)]")
    args+=(--resource "gpus/nvidia=[$CUDA_VISIBLE_DEVICES]")
fi
# Logical accounting only: HQ never stops a task from using more (Slurm's cgroup caps the
# whole node). SLURM_MEM_PER_NODE is in MB, the unit HQ uses for mem
if [[ -n ${SLURM_MEM_PER_NODE:-} ]]; then
    args+=(--resource "mem=sum($SLURM_MEM_PER_NODE)")
fi

echo "$(hostname): hq worker start ${args[*]}"
exec "$hq" worker start "${args[@]}"
