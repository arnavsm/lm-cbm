seed=$1 

python med-exp/vindxr/train_cbm.py -dataset vindxr --encoder_model inceptionv3 --pretrained -epochs 25 -num_attributes 22 -num_classes 6 -seed $seed --attr_loss_weight 0.1 --optimizer adam --scheduler_step 100 -lr 0.005
