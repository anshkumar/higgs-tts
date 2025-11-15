#!/bin/bash
# Multi-GPU training script for Higgs TTS using Accelerate

# Set the number of GPUs you want to use
export NUM_GPUS=8

# Check if config file exists
if [ ! -f "config.yaml" ]; then
    echo "Error: config.yaml not found!"
    exit 1
fi

# Check if accelerate_config.yaml exists
if [ ! -f "accelerate_config.yaml" ]; then
    echo "Error: accelerate_config.yaml not found!"
    exit 1
fi

echo "========================================"
echo "Higgs TTS Multi-GPU Training"
echo "========================================"
echo "Number of GPUs: $NUM_GPUS"
echo "Config file: config.yaml"
echo "Accelerate config: accelerate_config.yaml"
echo "========================================"

# Run training with accelerate
accelerate launch \
    --config_file accelerate_config.yaml \
    train.py

echo "========================================"
echo "Training complete!"
echo "========================================"

