#!/bin/bash

if [ -z "$1" ]; then
  echo "Usage: bash $0 <seed>"
  exit 1
fi

seed=$1

# Run standard joint model
python src/med-exp/vindxr/vindxr_analysis.py --seed $seed --model_type joint
python src/med-exp/vindxr/vindxr_analysis.py --seed $seed --model_type independent
python src/med-exp/vindxr/vindxr_analysis.py --seed $seed --model_type sequential


# Uncomment for different train variations if needed
# python src/med-exp/vindxr/vindxr_analysis.py --seed $seed --model_type joint --train_variation half
# python src/med-exp/vindxr/vindxr_analysis.py --seed $seed --model_type joint --train_variation loss

# Uncomment to run other model types
# python src/med-exp/vindxr/vindxr_analysis.py --seed $seed --model_type cem
# python src/med-exp/vindxr/vindxr_analysis.py --seed $seed --model_type probcbm