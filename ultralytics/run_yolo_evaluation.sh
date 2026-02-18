#!/bin/bash

# --- Configuration ---
# Ensure this matches your actual python filename
PYTHON_SCRIPT="eval_100scenes_yolo.py" 

DATA_ROOT="/n/analyticsdata/thesis/Jacob_Justad/scenes100/scenes100"

# Path where training runs were saved (Matched to your training script)
WEIGHTS_BASE_DIR="/n/analyticsdata/thesis/Jacob_Justad/Yolo_Ensembly_clean/"

# --- Experiment Parameters ---
MODELS=("n" "l")
SCENES=("winter_001"
)
FUSION_MODES=("no_Fusion" "Fusion")

IMGSZ="640"
FREEZE="11"

# --- Experiment Loop ---
echo "Starting comprehensive YOLO evaluation run"

for scene_id in "${SCENES[@]}"; do
    for model_scale in "${MODELS[@]}"; do
        for fusion_mode in "${FUSION_MODES[@]}"; do
            
            echo "===================================================="
            echo "▶️  Processing: Scene=${scene_id}, Scale=${model_scale}, Mode=${fusion_mode}"
            echo "----------------------------------------------------"

            # --- 1. Construct the Run Name (Matching your training script) ---
            # Pattern from training: yolo11{scale}_{scene}_{mode}_imgsz{res}_frz{frz}
            RUN_NAME="yolo11${model_scale}_${scene_id}_${fusion_mode}_imgsz${IMGSZ}_frz"
            CHECKPOINT_PATH="${WEIGHTS_BASE_DIR}/${RUN_NAME}/weights/last.pt"

            # --- 2. Check for Checkpoint (with fallback) ---
            if [ ! -f "$CHECKPOINT_PATH" ]; then
                # Fallback: Try looking for a folder without the imgsz/frz suffixes
                ALT_RUN_NAME="yolo11${model_scale}_${scene_id}_${fusion_mode}"
                ALT_CHECKPOINT_PATH="${WEIGHTS_BASE_DIR}/${ALT_RUN_NAME}/weights/last.pt"
                
                if [ -f "$ALT_CHECKPOINT_PATH" ]; then
                    echo "   ⚠️ Standard path failed. Found legacy path: ${ALT_CHECKPOINT_PATH}"
                    CHECKPOINT_PATH="$ALT_CHECKPOINT_PATH"
                else
                    echo "      ❌ Checkpoint not found at: ${CHECKPOINT_PATH}"
                    echo "      ❌ Also checked: ${ALT_CHECKPOINT_PATH}"
                    echo "      Skipping this run."
                    echo ""
                    continue
                fi
            fi
            
            # --- 3. Output Directories ---
            # Distinct folders for Fusion vs No_Fusion
            VIZ_DIR="viz_yoloENSEMBLE_${model_scale}_${fusion_mode}_conf_0"
            OUTPUT_DIR="eval_results_WINTER_new_v3ENSEMBLE${model_scale}_${fusion_mode}_conf_0"
            
            echo "   Found Checkpoint: ${CHECKPOINT_PATH}"
            echo "   Viz Dir:          ${VIZ_DIR}"
            echo "   Results Dir:      ${OUTPUT_DIR}"
            echo ""

            # --- 4. Run Python Script ---
            python3 "$PYTHON_SCRIPT" \
                --checkpoint="$CHECKPOINT_PATH" \
                --scenes100_path="$DATA_ROOT" \
                --video_id="$scene_id" \
                --scale="$model_scale" \
                --mode="$fusion_mode" \
                --device="cuda" \
                --conf_thresh=0.01 \
                --batch_size=8 \
                --viz_dir="$VIZ_DIR" \
                --output_dir="$OUTPUT_DIR" \
                --model_type="yolo11" \
                --save_viz

            echo "✅ Finished run for Scene=${scene_id}, Scale=${model_scale}, Mode=${fusion_mode}"
        done
    done
done

echo "🎉 All YOLO evaluation experiments are complete."
