#!/bin/bash 

seed=$1 

python src/experiments/cub_analysis.py --seed $seed 
# python src/experiments/cub_analysis.py --seed $seed --train_variation loss
# python src/experiments/cub_analysis.py --seed $seed --train_variation half 
# python src/experiments/impact/cub_label_free.py --seed $seed

# python src/experiments/cub_analysis.py --seed $seed --model_type cem 
# python src/experiments/cub_analysis.py --seed $seed --model_type probcbm 
