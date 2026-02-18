#!/bin/bash

# --- CONFIGURATION ---
PYTHON_SCRIPT="Custom_dataset_fusion.py"  # The name of your python file
MEMORY_THRESHOLD_MIB=4000        # Threshold in MiB. (1000 = 1GB). 
                                 # If usage is below this, we consider the GPU "empty".
REQUIRED_DURATION=500             # Seconds the GPU must be empty before starting
CHECK_INTERVAL=30                 # How often to check (in seconds)

# --- INTERNAL VARIABLES ---
IDLE_COUNTER=0

echo "----------------------------------------------------------------"
echo "Waiting for GPU Memory usage to drop below ${MEMORY_THRESHOLD_MIB} MiB for $REQUIRED_DURATION seconds..."
echo "----------------------------------------------------------------"

while true; do
    # Get the highest memory usage across all GPUs (in MiB)
    # Returns just the number (e.g. "450")
    MEM_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -n1)

    # Check if GPU memory is low (Idle)
    if [ "$MEM_USED" -lt "$MEMORY_THRESHOLD_MIB" ]; then
        # Increment the counter
        ((IDLE_COUNTER+=CHECK_INTERVAL))
        
        # Calculate remaining time for display
        REMAINING=$((REQUIRED_DURATION - IDLE_COUNTER))
        if [ $REMAINING -lt 0 ]; then REMAINING=0; fi

        # Print status on the same line
        echo -ne "GPU is free (${MEM_USED} MiB used). Starting in ${REMAINING}s...    \r"

        # If we have waited long enough, start the script
        if [ "$IDLE_COUNTER" -ge "$REQUIRED_DURATION" ]; then
            echo ""
            echo "----------------------------------------------------------------"
            echo "GPU is free! Starting $PYTHON_SCRIPT..."
            echo "----------------------------------------------------------------"
            
            # RUN YOUR PYTHON SCRIPT HERE
            python3 "$PYTHON_SCRIPT"
            
            exit 0
        fi

    else
        # If GPU memory is high, reset the counter
        if [ "$IDLE_COUNTER" -gt 0 ]; then
            echo -e "\nDetected High VRAM usage (${MEM_USED} MiB). Timer reset."
        fi
        IDLE_COUNTER=0
        echo -ne "GPU is busy (${MEM_USED} MiB used). Waiting...                     \r"
    fi

    # Wait before checking again
    sleep $CHECK_INTERVAL
done