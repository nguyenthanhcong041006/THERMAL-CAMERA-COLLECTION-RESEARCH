#!/bin/bash
# ==========================================================================
#  TATO -- Unified AI Training & 1Hz GPU Telemetry Script for Linux Hosts
#  Supports 4 target ENT backbones: ResNet-50, Swin-T, MobileNetV2, DenseNet-121
# ==========================================================================

# Move to the directory containing this script
cd "$(dirname "$0")"

CHOICE="${1}"

if [ -z "$CHOICE" ]; then
    echo "=================================================================="
    echo "   TATO -- SELECT TRAINING MODEL (Linux Training Node)"
    echo "=================================================================="
    echo "  1) ResNet-50    (Standard CNN, 25.6M params, 4.12 GFLOPs)"
    echo "  2) Swin-T       (Vision Transformer, 28.3M params, 4.50 GFLOPs)"
    echo "  3) MobileNetV2  (Lightweight CNN, 3.5M params, 0.30 GFLOPs)"
    echo "  4) DenseNet-121 (Dense connections, 8.0M params, 2.88 GFLOPs)"
    echo "=================================================================="
    read -p "Select option [1-4] (Default: 1): " CHOICE_INPUT
    CHOICE="${CHOICE_INPUT:-1}"
fi

case "$CHOICE" in
    1|resnet50|ResNet-50|resnet)
        MODEL_NAME="ResNet-50"
        DEF_BATCH=32
        DEF_PREC="AMP"
        ;;
    2|swin|Swin-T|swin_t|swin-tiny)
        MODEL_NAME="Swin-T"
        DEF_BATCH=16
        DEF_PREC="AMP"
        ;;
    3|mobilenet|MobileNetV2|mobilenetv2|mobilenet_v2)
        MODEL_NAME="MobileNetV2"
        DEF_BATCH=32
        DEF_PREC="AMP"
        ;;
    4|densenet|DenseNet-121|densenet121|densenet_121)
        MODEL_NAME="DenseNet-121"
        DEF_BATCH=32
        DEF_PREC="AMP"
        ;;
    *)
        MODEL_NAME="$CHOICE"
        DEF_BATCH=32
        DEF_PREC="AMP"
        ;;
esac

BATCH_SIZE="${2:-$DEF_BATCH}"
PRECISION="${3:-$DEF_PREC}"

echo ""
echo "[*] Selected Model   : $MODEL_NAME"
echo "[*] Batch Size       : $BATCH_SIZE"
echo "[*] Precision        : $PRECISION"
echo ""

# YOUR TRAINING COMMAND:
# Adjust this command to match your local training script arguments:
TRAIN_CMD="python3 train.py --model $MODEL_NAME --batch_size $BATCH_SIZE --precision $PRECISION"

# Or if your train.py does not take CLI flags:
# TRAIN_CMD="python3 train.py"

python3 run_train_with_telemetry.py \
    --cmd "$TRAIN_CMD" \
    --model "$MODEL_NAME" \
    --batch_size "$BATCH_SIZE" \
    --precision "$PRECISION"
