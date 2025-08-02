#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2
export MASTER_ADDR=localhost
export MASTER_PORT=12355
export WORLD_SIZE=3

echo "Starting TimeSAE distributed training on 3 A100 GPUs..."
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "MASTER_PORT: $MASTER_PORT"

cd timesae 
python main.py \
    --n_features 10 \
    --n_timesteps 128 \
    --concept_dim 2560 \
    --batch_size 64 \
    --learning_rate 1e-3 \
    --num_epochs 100 \
    --world_size 3 \
    --port 12355 \
    --synthetic_data \
    --n_train_samples 10000 \
    --n_val_samples 2000 \
    --use_black_box \
    --log_dir logs \
    --checkpoint_dir checkpoints \
    --output_dir results \
    --log_interval 50 \
    --save_interval 500 \
    --generate_explanations

echo "Training completed!"
echo "Results saved in: results/"
echo "Checkpoints saved in: checkpoints/"
echo "Logs saved in: logs/"