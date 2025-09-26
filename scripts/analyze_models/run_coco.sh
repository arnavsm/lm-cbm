#!/bin/bash 
# Check if a seed is provided
if [ -z "$1" ]; then
  echo "Usage: bash $0 <seed>"
  exit 1
fi
seed=$1 

python src/experiments/coco_analysis.py --seed $seed 
# python coco_analysis.py --seed $seed --train_variation half --scale_lr 5   
# python coco_analysis.py --seed $seed --train_variation loss --scale_factor 1.25

# python src/experiments/coco_analysis.py --seed $seed --model_type cem 
# python src/experiments/coco_analysis.py --seed $seed --model_type probcbm 
