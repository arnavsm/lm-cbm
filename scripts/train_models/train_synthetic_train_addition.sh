#!/bin/bash

seed=$1 

# echo "Freeze + Train"
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation half --scale_lr 1
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation half --scale_lr 2
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation half --scale_lr 3
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation half --scale_lr 4
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation half --scale_lr 5 


# echo "Concept Correlation"
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation loss --scale_factor 1
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation loss --scale_factor 1.25 
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation loss --scale_factor 1.5
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation loss --scale_factor 2
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation loss --scale_factor 3 

# echo "Independent Models"
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed -model_type independent

# echo "Adversarial Model"
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small3 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial 
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small4 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial 
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small5 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial 
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small6 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial 
# python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial 

echo "Adversarial Ablation"
python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial --adversarial_weight 0.1
python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial --adversarial_weight 0.25
python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial --adversarial_weight 0.5
python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial --adversarial_weight 1

python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial --adversarial_epsilon 0.01
python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial --adversarial_epsilon 0.05
python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial --adversarial_epsilon 0.1
python ConceptBottleneck/train_cbm.py -dataset synthetic_object/synthetic_2 --encoder_model small7 -epochs 50 -num_attributes 4 -num_classes 2 -seed $seed --train_variation adversarial --adversarial_epsilon 0.25
