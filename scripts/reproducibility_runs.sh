#!/bin/bash
echo "=========================================="
echo "TimeSAE Complete Results Reproduction"
echo "=========================================="
echo "This script reproduces all results from the paper:"
echo "'TimeSAE: Sparse Decoding for Faithful Explanations of Black-Box Time Series Models'"
echo ""
echo "Expected runtime: 48-72 hours on 3x A100 GPUs"
echo "Start time: $(date)"
echo ""


export CUDA_VISIBLE_DEVICES=0,1,2
export WORLD_SIZE=3
export MASTER_ADDR=localhost
export MASTER_PORT=12355


mkdir -p .results/paper_reproduction
mkdir -p .results/paper_reproduction/logs
mkdir -p .results/paper_reproduction/checkpoints
mkdir -p .results/paper_reproduction/visualizations
mkdir -p .results/paper_reproduction/metrics


SEEDS=(42 123 456 789 321 654 987 147 258 369)

echo "Using seeds: ${SEEDS[@]}"
echo "Output directory: .results/paper_reproduction/"
echo ""

# Paper parameters (exact values from Table 1 and experimental setup and see Appendix Table 5)
PAPER_PARAMS="--eta 0.1 --alpha 0.8 --lam 0.1 --temperature 0.1 --lr 1e-3 --weight_decay 1e-4 --batch_size 32"


run_experiment() {
    local dataset=$1
    local black_box=$2
    local seed=$3
    local activation=$4
    
    echo "Running: Dataset=$dataset, BlackBox=$black_box, Seed=$seed, Activation=$activation"
    
    python main.py \
        --dataset $dataset \
        --black_box_model $black_box \
        --activation_type $activation \
        --seed $seed \
        --world_size 3 \
        --num_epochs 100 \
        $PAPER_PARAMS \
        --output_dir ".results/paper_reproduction/${dataset}_${black_box}_${activation}_seed${seed}" \
        --log_dir ".results/paper_reproduction/logs" \
        --checkpoint_dir ".results/paper_reproduction/checkpoints" \
        --save_interval 1000 \
        --log_interval 50 \
        --generate_explanations \
        2>&1 | tee ".results/paper_reproduction/logs/${dataset}_${black_box}_${activation}_seed${seed}.log"
    
    if [ $? -eq 0 ]; then
        echo "✓ Completed: $dataset-$black_box-$activation-seed$seed"
    else
        echo "✗ Failed: $dataset-$black_box-$activation-seed$seed"
        return 1
    fi
}

# Function to aggregate results across seeds (see Appendix Table 5)
aggregate_results() {
    local dataset=$1
    local black_box=$2
    local activation=$3
    
    echo "Aggregating results for $dataset-$black_box-$activation..."
    
    python scripts/aggregate_results.py \
        --pattern ".results/paper_reproduction/${dataset}_${black_box}_${activation}_seed*/results.json" \
        --output ".results/paper_reproduction/metrics/${dataset}_${black_box}_${activation}_aggregated.json" \
        --compute_statistics
}

echo "=========================================="
echo "PHASE 1: SYNTHETIC DATASETS"
echo "=========================================="

# Synthetic datasets: FreqShapes and SeqComb-UV
SYNTHETIC_DATASETS=("freqshapes" "seqcomb")
BLACK_BOX_MODELS=("transformer" "patchts" "timegpt" "chronos")
ACTIVATIONS=("jumprelu" "topk")

echo "Generating synthetic datasets..."
python src/generate_synthetic_data.py --all_datasets --output_dir data/

for dataset in "${SYNTHETIC_DATASETS[@]}"; do
    for black_box in "${BLACK_BOX_MODELS[@]}"; do
        echo ""
        echo "Starting experiments: $dataset with $black_box"
        echo "----------------------------------------"
        
        # Train black-box model first
        echo "Training black-box model: $black_box"
        python train_black_box.py \
            --model $black_box \
            --dataset $dataset \
            --epochs 50 \
            --lr 1e-3 \
            --save_dir "models/${black_box}_${dataset}" \
            --seed 42
        
        if [ $? -ne 0 ]; then
            echo "Failed to train black-box model: $black_box for $dataset"
            continue
        fi