#!/bin/bash
# Copy the LIBERO training datasets of every condition from the login node's local NVMe (invisible to compute nodes)
# to the shared disk under data/xeval_stage/policy_datasets_v2/ (audit 2026-11-16, F16). Existing files there
# (oracle, svc_point, oracle_nm, the control conditions) are kept. About 35 GB more; /export has ~400 GB free.
#   bash scripts/archive_policy_datasets_v2.sh          (idempotent; rerun after an interruption)
set -eu
cd "$(dirname "$0")/.."
SRC=$(readlink -f data/policy_datasets_v2)/libero_object/
DST=data/xeval_stage/policy_datasets_v2/libero_object/
mkdir -p "$DST"
nice -n 19 ionice -c 3 rsync -a --ignore-existing --info=progress2 "$SRC" "$DST"
du -sh "$DST"/* | sort -k2
