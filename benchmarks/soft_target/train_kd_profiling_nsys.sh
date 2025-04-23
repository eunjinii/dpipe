#!/bin/bash

DATASET="imagenet100"  # or cifar10, etc.
BATCH_RANGE="b6to10"
OUT_DIR="nsys_logs"
NSYS_OUTPUT="${OUT_DIR}/nsys_${DATASET}_${BATCH_RANGE}"
LOG_FILE="${OUT_DIR}/stdout_${DATASET}_${BATCH_RANGE}_$(date +%Y%m%d_%H%M%S).log"

# ====== Select image root based on dataset ======
if [ "$DATASET" = "imagenet100" ]; then
    DATASET_DIR="/nas-ssd/datasets/imagenet2012/imagenet"
else
    DATASET_DIR="/nas-ssd/datasets/CIFAR-10"
fi

mkdir -p "$OUT_DIR"

echo export CUDA_VISIBLE_DEVICES=3,4,5,6

# ====== Run Nsight Systems with profiling ======
nsys profile \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --sample=cpu \
  --gpu-metrics-devices=cuda-visible \
  --stats=true \
  --force-overwrite=true \
  --output="$NSYS_OUTPUT" \
  python train_kd_profiling.py \
    --img_root=$DATASET_DIR \
    --save_root=./results/st/ \
    --t_model=./results/base/base-i100-vit-large/model_best.pth.tar \
    --s_init=./results/base/base-i100-resnet152/initial_r152.pth.tar \
    --kd_mode=st \
    --lambda_kd=0.1 \
    --t_name=vit_large \
    --s_name=resnet152 \
    --T=4.0 \
    --data_name="$DATASET" \
    --num_class=100 \
    --batch_size=16 \
    --tspipe-enable \
    --tspipe-config=tspipe.yaml \
    --num-node=1 \
    --rank=0 \
    --ip=localhost \
    --note=kd-run \
    --epochs=1 \
  > "$LOG_FILE" 2>&1

# ====== Report ======
echo "=== Nsight Systems profiling complete ==="
echo "Trace saved to: ${NSYS_OUTPUT}.qdrep"
echo "Log saved to:   ${LOG_FILE}"
