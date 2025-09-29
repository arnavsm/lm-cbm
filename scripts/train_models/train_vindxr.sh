#!/bin/bash
# Run CBM training for VinDr-CXR dataset

SEED=42

python3 ConceptBottleneck/train_cbm.py \
  -dataset vindxr \
  -model_type joint \
  -num_attributes 22 \
  -num_classes 6 \
  -seed $SEED \
  -epochs 25 \
  -lr 0.01 \
  --encoder_model inceptionv3 \
  --optimizer adam \
  --attr_loss_weight 1.0 \
  --weight_decay 0.0004 \
  --pretrained