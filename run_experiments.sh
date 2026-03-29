#!/bin/bash
set -e

# Shrink or Sink - Experiment Pipeline
# Runs sequentially to avoid GPU contention

source .venv/bin/activate
mkdir -p experiments

echo "============================================"
echo "EXPERIMENT 1: Distill micro from current teacher"
echo "============================================"
python distill_v2.py \
    --data-dir ./data \
    --teacher-path experiments/teacher.pth \
    --save-path experiments/student_micro_fp32.pth \
    --model-type micro \
    --epochs 300 \
    --batch-size 128 \
    --lr 0.001 \
    --temperature 5.0 \
    --alpha 0.7 \
    --pl-threshold 0.80 \
    --eval-interval 10 2>&1 | tee experiments/exp1_distill_micro.log

echo ""
echo "============================================"
echo "EXPERIMENT 2: Distill nano from current teacher"
echo "============================================"
python distill_v2.py \
    --data-dir ./data \
    --teacher-path experiments/teacher.pth \
    --save-path experiments/student_nano_fp32.pth \
    --model-type nano \
    --epochs 300 \
    --batch-size 128 \
    --lr 0.001 \
    --temperature 5.0 \
    --alpha 0.7 \
    --pl-threshold 0.80 \
    --eval-interval 10 2>&1 | tee experiments/exp2_distill_nano.log

echo ""
echo "============================================"
echo "EXPERIMENT 3: KD+FixMatch micro from current teacher"
echo "============================================"
python distill_semi.py \
    --data-dir ./data \
    --teacher-path experiments/teacher.pth \
    --save-path experiments/student_semi_micro.pth \
    --model-type micro \
    --epochs 300 \
    --batch-size 32 \
    --mu 4 \
    --lr 0.001 \
    --threshold 0.80 \
    --lambda-u 0.5 \
    --eval-interval 10 2>&1 | tee experiments/exp3_semi_micro.log

echo ""
echo "============================================"
echo "EXPERIMENT 4: KD+FixMatch nano"
echo "============================================"
python distill_semi.py \
    --data-dir ./data \
    --teacher-path experiments/teacher.pth \
    --save-path experiments/student_semi_nano.pth \
    --model-type nano \
    --epochs 300 \
    --batch-size 32 \
    --mu 4 \
    --lr 0.001 \
    --threshold 0.80 \
    --lambda-u 0.5 \
    --eval-interval 10 2>&1 | tee experiments/exp4_semi_nano.log

echo ""
echo "============================================"
echo "ALL EXPERIMENTS COMPLETE"
echo "============================================"
echo "Check experiments/*.log for results"
