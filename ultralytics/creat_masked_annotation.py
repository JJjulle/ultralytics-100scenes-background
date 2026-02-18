import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image, ImageDraw

# ==============================================================================
# 1. VIDEO LIST
# ==============================================================================

SCENES_LIST = [
    "winter_001"
]

# ==============================================================================
# 2. HELPER FUNCTIONS (MATCHING YOUR YOLO SCRIPT)
# ==============================================================================

def load_video_mask(scenes100_root: Path, video_id: str, ref_w: int, ref_h: int):
    mask_json = scenes100_root / "masks.json"
    if not mask_json.exists():
        return None
    
    with open(mask_json, "r") as f:
        all_masks = json.load(f)
        
    polys = next((item.get("polygons", []) for item in all_masks if str(item.get("video")) == str(video_id)), None)
    if not polys:
        return None
        
    mask_img = Image.new("L", (ref_w, ref_h), 0)
    draw = ImageDraw.Draw(mask_img)
    for poly in polys:
        if isinstance(poly, dict):
            pts = list(zip(poly["all_points_x"], poly["all_points_y"]))
        else:
            it = iter(poly)
            pts = list(zip(it, it))
        if len(pts) >= 3:
            draw.polygon([(int(round(x)), int(round(y))) for x, y in pts], outline=1, fill=1)
            
    return np.array(mask_img, dtype=np.uint8) > 0

def bbox_corners_in_mask(b, mask_bool):
    """
    Checks if any corner of the box is inside the mask.
    Assumes box 'b' is [x1, y1, x2, y2].
    """
    if mask_bool is None:
        return False
    x1, y1, x2, y2 = b
    H, W = mask_bool.shape
    x1, x2 = int(np.clip(x1, 0, W - 1)), int(np.clip(x2, 0, W - 1))
    y1, y2 = int(np.clip(y1, 0, H - 1)), int(np.clip(y2, 0, H - 1))
    
    return mask_bool[y1, x1] or mask_bool[y1, x2] or mask_bool[y2, x1] or mask_bool[y2, x2]

# ==============================================================================
# 3. MAIN LOGIC
# ==============================================================================

def process_video(root_path, vid):
    ann_path = root_path / "annotation" / vid / "annotations.json"
    if not ann_path.exists():
        # Some videos in the list might not have annotations prepared yet
        return

    with open(ann_path, 'r') as f:
        data = json.load(f)

    # Detect dimensions from the first image entry to create the mask
    if isinstance(data, list) and len(data) > 0:
        ref_w = int(data[0]['width'])
        ref_h = int(data[0]['height'])
    else:
        # Empty or invalid file
        return

    mask_bool = load_video_mask(root_path, vid, ref_w, ref_h)
    
    # If no mask exists, we just copy the file to the new name so scripts don't break
    if mask_bool is None:
        out_path = root_path / "annotation" / vid / "annotations_masked.json"
        with open(out_path, 'w') as f:
            json.dump(data, f, indent=2)
        return

    filtered_data = []
    removed_count = 0
    total_count = 0

    # Iterate over images (the file is a list of image objects)
    for img_entry in data:
        new_entry = img_entry.copy()
        new_anns = []
        
        for obj in img_entry.get("annotations", []):
            total_count += 1
            
            # === CRITICAL: YOLO LOGIC ===
            # Your YOLO script explicitly treated obj["bbox"] as [x1, y1, x2, y2].
            # We replicate that exact interpretation here.
            x1, y1, x2, y2 = map(float, obj["bbox"])
            
            # Check corners
            if bbox_corners_in_mask([x1, y1, x2, y2], mask_bool):
                removed_count += 1
                continue  # SKIP adding this annotation (Remove it)
            
            new_anns.append(obj)
        
        new_entry['annotations'] = new_anns
        filtered_data.append(new_entry)

    out_path = root_path / "annotation" / vid / "annotations_masked.json"
    with open(out_path, 'w') as f:
        json.dump(filtered_data, f, indent=2)

    if removed_count > 0:
        print(f"[{vid}] Removed {removed_count} / {total_count} GTs.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes100_path", type=str, required=True, help="Path to scenes100 root folder")
    args = parser.parse_args()
    
    root = Path(args.scenes100_path)
    if not root.exists():
        print(f"Error: Path {root} does not exist.")
        return

    print(f"Generating masked ground truth for {len(SCENES_LIST)} videos...")
    
    for vid in tqdm(SCENES_LIST):
        process_video(root, vid)
        
    print("\n✅ Done! created 'annotations_masked.json' in every video folder.")

if __name__ == "__main__":
    main()