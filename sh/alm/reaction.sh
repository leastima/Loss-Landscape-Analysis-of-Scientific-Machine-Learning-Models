#!/bin/bash
# =====================================================
# 智能GPU批量实验脚本 for Reaction PDE (限制并发数 N=4)
# - 直接按 device_ids 轮流分配 GPU
# - 参数固定，与示例命令一致
# - 最多同时运行 N=4 个任务
# =====================================================

# ============ 用户配置区 ============
device_ids=(0 1)   # 可用 GPU 列表
rho_list=(1 2 3 4 5 6 7 8 9 10 11 12)
numres_list=(2 5 10 50 100 250 500 1000 2000 5000 10000 20000)
skip_rho_list=(2 4 5 6 8 10)                # 已完成的 rho
skip_numres_list=(10 50 100 500 1000 2000 5000 10000)  # 已完成的 num_res
seednum=5
save_path="output"
pde="reaction"
pde_params_template='{"rho":%d}'
hc="alm"
alm_weight_decay=0

# 固定 ALM 参数（和示例命令一致）
L=1
alm_L=100
alm_beta=1.1
alm_iter=100

MAX_JOBS=4      # 最多同时运行的任务数
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

device_count=${#device_ids[@]}
next_device_idx=0

# ============ 工具函数 ============
# 获取当前正在运行的后台任务数量
get_running_jobs() {
  jobs -rp | wc -l
}

# 判断元素是否在列表中
in_list() {
  local target=$1
  shift
  for item in "$@"; do
    if [[ "$item" == "$target" ]]; then
      return 0
    fi
  done
  return 1
}

# ============ 主循环 ============
exp_count=0
seed_list=$(seq 0 $((seednum - 1)))

for seed in $seed_list; do
  for rho in "${rho_list[@]}"; do
    for numres in "${numres_list[@]}"; do

      # 跳过已完成的 rho x num_res 组合
      if in_list "$rho" "${skip_rho_list[@]}" && in_list "$numres" "${skip_numres_list[@]}"; then
        echo "[SKIP] Seed=$seed | rho=$rho | num_res=$numres 已完成，跳过..."
        continue
      fi

      # 控制最大并发任务数
      while [ "$(get_running_jobs)" -ge "$MAX_JOBS" ]; do
        echo "[INFO] 当前已有 $(get_running_jobs) 个任务在运行，等待空位..."
        sleep 10
      done

      # 轮询分配 GPU
      device_id=${device_ids[$next_device_idx]}
      next_device_idx=$(( (next_device_idx + 1) % device_count ))

      # 构造 PDE 参数 JSON
      pde_params=$(printf "$pde_params_template" "$rho")

      echo "=========================================================="
      echo "实验 #$exp_count"
      echo "Seed=$seed | rho=$rho | num_res=$numres | GPU=$device_id"
      echo "=========================================================="

      # 构建命令
      cmd="python run_experiment.py \
        --save_path $save_path \
        --pde $pde \
        --pde_params '$pde_params' \
        --new_data \
        --save_model \
        --initial_seed $seed \
        --hc $hc \
        --L $L \
        --alm_L $alm_L \
        --alm_beta $alm_beta \
        --alm_iter $alm_iter \
        --alm_weight_decay $alm_weight_decay \
        --device $device_id \
        --num_res $numres"

      log_file="$LOG_DIR/seed${seed}_rho${rho}_numres${numres}.log"

      echo "[RUNNING] $cmd > $log_file 2>&1 &"
      eval "$cmd > $log_file 2>&1 &"
      exp_count=$((exp_count + 1))

      # 稍等以避免GPU争用
      sleep 5
    done
  done
done

wait
echo "✅ 所有实验已完成！"
