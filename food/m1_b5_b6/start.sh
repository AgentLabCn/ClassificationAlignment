#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="python3"
job="${1:-}"
gpu="${2:-}"
if [[ ! -x "$python_bin" ]]; then echo "请检查 prune_env 路径"; exit 1; fi
if [[ "$job" == check ]]; then exec "$python_bin" -u run.py check; fi
if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then echo "第二个参数请填一张空闲且已分配的卡号"; exit 1; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
case "$job" in
  verify) exec "$python_bin" -u verify_moe.py --pairs "${3:-3}" ;;
  b5|b6|m1) exec "$python_bin" -u run.py "$job" --batch unified ;;
  reuse-m1) exec "$python_bin" -u run.py m1 --batch unified --reuse-m1 ../runs/m1_main ;;
  small) exec "$python_bin" -u supplement.py b5 ;;
  direct) exec "$python_bin" -u supplement.py direct ;;
  *) echo '用法 bash start.sh [verify|b5|b6|m1|reuse-m1|small|direct] GPU编号'; exit 2 ;;
esac
