# Custom Dataset Fusion Training Guide

## Thesis Repository
[rf-detr-Background-Scenes100](https://github.com/JJjulle/rf-detr-Background-Scenes100)

RF-DETR implementation and scene labelings can also be found there.

## Training Entrypoint
To initiate training, run the following script located in this repository:
`Custom_dataset_fusion.py`

## Scenes100 Setup
> **Prerequisite:** Before running any training, you must have the Scenes100 images and labels available locally. The scene labelings and further dataset details can be found in the [thesis repository](https://github.com/JJjulle/rf-detr-Background-Scenes100).

The Scenes100 dataset is wired by passing specific arguments within `Custom_dataset_fusion.py`. Ensure the following parameters point to your local dataset:

* **`scenes100_path`**: The root directory of the Scenes100 dataset (must contain `images/` and `annotation/` folders).
* **`ann_file`**: The training annotations file for the selected video.
* **`ann_file_valid`**: The validation annotations file for the selected video.
* **`video_id`**: The unique Scenes100 video identifier.

> **Note:** If you move the dataset location, you must update these fields in `Custom_dataset_fusion.py` to reflect the new path.

## Fusion Behavior
Fusion training is controlled by the script’s fusion flag/boolean in `Custom_dataset_fusion.py`:
* **Enabled:** The trainer is created with fusion capabilities active.
* **Disabled:** A standard non-fusion trainer is used.

## Create `make_video_yamls` for All Configs
To generate per-video YAML files for every configuration, follow these steps:

1. **Verify Configs:** Ensure all base configs exist in your config directory.
2. **Run Script:** Execute the `make_video_yamls` script, pointing it at the config directory and your desired output directory.
3. **Result:** The script will iterate over each config and produce one YAML per video/config combination.

## Adding Training Configs
You can add new training configurations directly in `Custom_dataset_fusion.py` by extending the config list or loop used to launch runs.

**Typical additions include:**
* A new configuration name or identifier.
* Updated hyperparameters (e.g., `epochs`, `batch size`, `resolution`, `freeze options`).
* The output directory suffix (to ensure runs do not overwrite each other).

> **Important:** After defining a new config, ensure it is included in the execution loop so that it is actually processed during training.

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) — for providing the YOLO framework and tooling used throughout this project.
- [Scenes100 (cvlab-stonybrook)](https://github.com/cvlab-stonybrook/scenes100) — for the Scenes100 dataset and benchmark.