#!/bin/bash
# Train only the sequential CBM model for VinDr-CXR

SEED=42
DATASET="vindxr"
EPOCHS=25
LR=0.01
ENCODER="inceptionv3"
NUM_ATTRIBUTES=22
NUM_CLASSES=6
OPTIMIZER="adam"

MODEL="sequential"

echo "Training $MODEL model..."
python3 ConceptBottleneck/train_cbm.py \
    -dataset $DATASET \
    -model_type $MODEL \
    -num_attributes $NUM_ATTRIBUTES \
    -num_classes $NUM_CLASSES \
    -seed $SEED \
    -epochs $EPOCHS \
    -lr $LR \
    --encoder_model $ENCODER \
    --optimizer $OPTIMIZER \
    --attr_loss_weight 1.0 \
    --weight_decay 0.0004 \
    --pretrained