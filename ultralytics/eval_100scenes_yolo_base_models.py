# evaluate_yolo_final.py
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import copy

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# NOT WOTKING....
# Assuming your custom classes are in a file named Custom_dataset_fusion.py
from Custom_dataset_fusion import MidFusionDetectionModel, MyCOCOYOLODataset

# Ultralytics Imports
from ultralytics import YOLO
from ultralytics.utils.ops import scale_boxes

# List of videos to evaluate on
video_id_list = sorted(list(set(['001', '003', '005', '006', '007', '008', '009', '011', '012', '013', '014', '015', '016', '017', '019', '020', '023', '025', '027', '034', '036', '039', '040', '043', '044', '046', '048', '049', '050', '051', '053', '054', '055', '056', '058', '059', '060', '066', '067', '068', '069', '070', '071', '073', '074', '075', '076', '077', '080', '085', '086', '087', '088', '090', '091', '092', '093', '094', '095', '098', '099', '105', '108', '110', '112', '114', '115', '116', '117', '118', '125', '127', '128', '129', '130', '131', '132', '135', '136', '141', '146', '148', '149', '150', '152', '154', '156', '158', '159', '160', '161', '164', '167', '169', '170', '171', '172', '175', '178', '179'])))

# =================================================================================
# == HELPER FUNCTIONS (MASKING, VISUALIZATION, UTILITIES)
# =================================================================================
COCO_STAT_KEYS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
def _stats_to_dict(stats_arr: np.ndarray) -> dict:
    return {k: float(stats_arr[i]) if i < len(stats_arr) else float('nan') for i, k in enumerate(COCO_STAT_KEYS)}
def _ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)
def xyxy_to_xywh(b):
    x1, y1, x2, y2 = b
    return [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))]
def _xywh_to_xyxy(b):
    x, y, w, h = map(float, b)
    return [x, y, x + w, y + h]

def load_video_mask(scenes100_root: Path, video_id: str, ref_w: int, ref_h: int):
    mask_json = scenes100_root / "masks.json"
    if not mask_json.exists(): return None
    with open(mask_json, "r") as f: all_masks = json.load(f)
    polys = next((item.get("polygons", []) for item in all_masks if str(item.get("video")) == str(video_id)), None)
    if not polys: return None
    mask_img = Image.new("L", (ref_w, ref_h), 0)
    draw = ImageDraw.Draw(mask_img)
    for poly in polys:
        if isinstance(poly, dict): pts = list(zip(poly["all_points_x"], poly["all_points_y"]))
        else: it = iter(poly); pts = list(zip(it, it))
        if len(pts) >= 3:
            draw.polygon([(int(round(x)), int(round(y))) for x, y in pts], outline=1, fill=1)
    return np.array(mask_img, dtype=np.uint8) > 0

def bbox_corners_in_mask(b, mask_bool):
    if mask_bool is None: return False
    x1, y1, x2, y2 = b; H, W = mask_bool.shape
    x1, x2 = int(np.clip(x1, 0, W - 1)), int(np.clip(x2, 0, W - 1))
    y1, y2 = int(np.clip(y1, 0, H - 1)), int(np.clip(y2, 0, H - 1))
    return mask_bool[y1, x1] or mask_bool[y1, x2] or mask_bool[y2, x1] or mask_bool[y2, x2]

def _draw_boxes(img: Image.Image, anns, color, width=3, with_labels=True):
    out = img.copy()
    drw = ImageDraw.Draw(out)
    for a in anns:
        x1, y1, x2, y2 = a['bbox']
        drw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        if with_labels:
            label = f"Cls {a['category_id']}"
            if 'score' in a: label += f": {a['score']:.2f}"
            drw.text((x1 + 5, y1 + 5), label, fill=color)
    return out

def _overlay_mask(img: Image.Image, mask_bool: np.ndarray | None, alpha=0.3):
    if mask_bool is None: return img
    h, w = mask_bool.shape
    if img.size != (w, h):
        mask_img_resized = Image.fromarray(mask_bool.astype(np.uint8) * 255, 'L').resize(img.size, Image.NEAREST)
        mask = np.array(mask_img_resized) > 0
    else:
        mask = mask_bool
    rgba = img.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (255, 0, 0, int(255 * alpha)))
    mask_img_alpha = Image.fromarray((mask.astype(np.uint8) * 255), 'L')
    out = Image.alpha_composite(rgba, Image.composite(overlay, Image.new("RGBA", rgba.size, (0, 0, 0, 0)), mask_img_alpha))
    return out.convert("RGB")

def save_gt_and_det_visuals_with_mask(img_path, mask_bool, gt_xywh_list, det_xyxy_list, out_dir, stem):
    _ensure_dir(Path(out_dir))
    try:
        base = Image.open(img_path).convert("RGB")
    except FileNotFoundError:
        print(f"⚠️ Warning: Could not find image for visualization at {img_path}")
        return
    gts_xyxy = [{'bbox': _xywh_to_xyxy(g['bbox']), 'category_id': int(g['category_id'])} for g in gt_xywh_list]
    dets_xyxy = [{'bbox': d['bbox'], 'category_id': int(d['category_id']), 'score': float(d['score'])} for d in det_xyxy_list]
    
    img_gt = _overlay_mask(base.copy(), mask_bool)
    img_gt = _draw_boxes(img_gt, gts_xyxy, color=(0, 255, 0), with_labels=True)
    img_gt.save(str(Path(out_dir) / f"{stem}_GT_masked.jpg"))
    
    img_dt = _overlay_mask(base.copy(), mask_bool)
    img_dt = _draw_boxes(img_dt, dets_xyxy, color=(255, 215, 0), with_labels=True)
    img_dt.save(str(Path(out_dir) / f"{stem}_DET_masked.jpg"))

# =================================================================================
# == CORE EVALUATION FUNCTION
# =================================================================================
@torch.no_grad()
def evaluate_one_video(args, model: YOLO, device, vid: str) -> dict:
    model_name_scale = f"yolo11{args.scale}"
    root = Path(args.scenes100_path)
    ann_file_valid = root / "annotation" / vid / "annotations.json"
    if not ann_file_valid.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_file_valid}")

    with open(ann_file_valid, 'r') as f: data = json.load(f)
    images, annotations, ann_id = [], [], 1
    for img_idx, per_img in enumerate(data, start=1):
        images.append({
            "id": img_idx, "file_name": Path(per_img["file_name"]).name,
            "width": int(per_img["width"]), "height": int(per_img["height"]),
        })
        for obj in per_img.get("annotations", []):
            x1, y1, x2, y2 = map(float, obj["bbox"])
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if bw > 0 and bh > 0:
                annotations.append({
                    "id": ann_id, "image_id": img_idx, "category_id": int(obj["category_id"]),
                    "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0,
                }); ann_id += 1
    categories = [{'id': 0, 'name': 'person'}, {'id': 1, 'name': 'vehicle'}]
    coco_like_data = {"images": images, "annotations": annotations, "categories": categories}
    
    coco_gt = COCO(); coco_gt.dataset = coco_like_data; coco_gt.createIndex()
    filename_to_id_map = {img['file_name']: img['id'] for img in coco_gt.dataset['images']}
    id_to_shape_map = {img['id']: (img['height'], img['width']) for img in coco_gt.dataset['images']} # H, W format

    first_img_info = coco_gt.loadImgs(next(iter(coco_gt.imgs)))[0]
    mask_bool = load_video_mask(root, vid, int(first_img_info["width"]), int(first_img_info["height"]))

    img_path = root / "annotation" / vid / "unmasked"
    dset = MyCOCOYOLODataset(
        img_path=img_path, ann_file=ann_file_valid, imgsz=args.imgsz,
        batch_size=args.batch_size, augment=False, include_background=(args.mode == 'Fusion'),
        background_folder=root / "valid_background" / vid / "inpaint", background_strategy='nearest',
        prefix=f"val_{vid}: ", data={'channels': 3}
    )
    if len(dset) == 0: raise ValueError(f"Dataset for video {vid} is empty.")
    loader = DataLoader(dset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=dset.collate_fn)

    model_names_inv = {v: k for k, v in model.names.items()}
    yolo_person_idx = model_names_inv.get("person", -1)
    vehicle_class_names = ["car", "bus", "truck"]
    yolo_vehicle_indices = {model_names_inv.get(n, -1) for n in vehicle_class_names if n in model_names_inv}
    yolo_vehicle_indices.discard(-1)

    results_coco_fmt = []
    print(f"Running inference on {len(dset)} images for video {vid}...")
    for batch in tqdm(loader, desc=f"Evaluating Video {vid}"):
        img_tensors = batch['img'].to(device).float() / 255.0
        image_ids_in_batch = [filename_to_id_map.get(Path(f).name) for f in batch['im_file']]
        original_filepaths = batch['im_file']



        predictions = model.predict(source=img_tensors, conf=args.conf_thresh, device=device, verbose=False)
        
        for j, (result, image_id) in enumerate(zip(predictions, image_ids_in_batch)):
            if image_id is None: continue
            
            #actually original shape...
            original_h, original_w = id_to_shape_map[image_id]
            scores = result.boxes.conf.cpu().numpy()
            original_labels = result.boxes.cls.cpu().numpy().astype(int)
            
            boxes_in_resized_space = result.boxes.xyxy.cpu().clone()
            
            boxes_absolute = scale_boxes((args.imgsz, args.imgsz), boxes_in_resized_space, (original_h, original_w)).numpy()

            remapped_labels = np.full_like(original_labels, -1, dtype=int)
            remapped_labels[original_labels == yolo_person_idx] = 0
            remapped_labels[np.isin(original_labels, list(yolo_vehicle_indices))] = 1
            keep_mask = (remapped_labels != -1)
            
            pre_mask_scores = scores[keep_mask]
            pre_mask_labels = remapped_labels[keep_mask]
            pre_mask_boxes = boxes_absolute[keep_mask]

            final_scores, final_labels, final_boxes = pre_mask_scores, pre_mask_labels, pre_mask_boxes
            if mask_bool is not None:
                mask_keep_mask = np.array([not bbox_corners_in_mask(b, mask_bool) for b in final_boxes], dtype=bool)
                final_scores = final_scores[mask_keep_mask]
                final_labels = final_labels[mask_keep_mask]
                final_boxes = final_boxes[mask_keep_mask]

            if args.save_viz:
                current_img_path = original_filepaths[j]
                gt_ann_ids = coco_gt.getAnnIds(imgIds=image_id)
                gt_anns = coco_gt.loadAnns(gt_ann_ids)
                det_list_for_viz = [{'bbox': box, 'category_id': label, 'score': score} for box, label, score in zip(final_boxes, final_labels, final_scores)]
                
                # ** NEW **: Use model_name_scale in the output path
                viz_out_dir = Path(args.viz_dir) / model_name_scale / vid
                save_gt_and_det_visuals_with_mask(
                    img_path=current_img_path, mask_bool=mask_bool,
                    gt_xywh_list=gt_anns, det_xyxy_list=det_list_for_viz,
                    out_dir=viz_out_dir, stem=Path(current_img_path).stem
                )

            for s, c, b in zip(final_scores, final_labels, final_boxes):
                results_coco_fmt.append({"image_id": image_id, "category_id": int(c), "bbox": xyxy_to_xywh(b), "score": float(s)})

    print(f"[eval:{vid}] Finished. Found {len(results_coco_fmt)} detections.")
    if not results_coco_fmt:
        stats = np.full(12, np.nan)
    else:
        if 'info' not in coco_gt.dataset: coco_gt.dataset['info'] = {}
        if 'licenses' not in coco_gt.dataset: coco_gt.dataset['licenses'] = []
        coco_dt = coco_gt.loadRes(results_coco_fmt)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        if args.remap_to_2class:
            coco_eval.params.catIds = [0, 1]
        coco_eval.evaluate(); coco_eval.accumulate(); coco_eval.summarize()
        stats = coco_eval.stats
    metrics = _stats_to_dict(stats)

    # ** NEW **: Use model_name_scale in the output path
    out_dir = Path(args.output_dir) / model_name_scale / vid
    _ensure_dir(out_dir)
    with open(out_dir / f"detections_{vid}.json", "w") as f: json.dump(results_coco_fmt, f)
    with open(out_dir / f"metrics_{vid}.json", "w") as f: json.dump({"video_id": vid, "metrics": metrics}, f, indent=2)
    return {"stats": stats, "metrics": metrics}

# =================================================================================
# == MAIN SCRIPT EXECUTION
# =================================================================================
def main():
    ap = argparse.ArgumentParser("Scenes100 Masked Validation for YOLO Models")
    ap.add_argument("--scenes100_path", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--video_id", type=str, required=True)
    ap.add_argument("--scale", type=str, default='n')
    ap.add_argument("--mode", type=str, default='no_Fusion')
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--conf_thresh", type=float, default=0.25)
    ap.add_argument("--remap_to_2class", action="store_true", default=True)
    ap.add_argument("--output_dir", type=str, default="eval_results_yolo")
    ap.add_argument("--save_viz", action="store_true", help="Save visualization images of GT and predictions.")
    ap.add_argument("--viz_dir", type=str, default="viz_yol_TESTSTST", help="Directory to save visualization images.")
    args = ap.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    vids = video_id_list if args.video_id.lower() == "all" else [v.strip() for v in args.video_id.split(",")]
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {args.checkpoint}")
    print(f"✅ Loading model: {args.checkpoint}")
    model = YOLO(args.checkpoint)
    
    model_name_scale = f"yolo11{args.scale}"
    if args.save_viz:
        print(f"✅ Visualizations will be saved to: {Path(args.viz_dir) / model_name_scale}")
    
    all_stats = []
    for vid in vids:
        print(f"\n--- Starting evaluation for video: {vid} ---")
        res = evaluate_one_video(args, model, device, vid)
        all_stats.append(res["stats"])

    if len(all_stats) > 0:
        M = np.stack(all_stats, axis=0)
        mean_stats, std_stats = np.nanmean(M, axis=0), np.nanstd(M, axis=0, ddof=0)
        mean_dict, std_dict = _stats_to_dict(mean_stats), _stats_to_dict(std_stats)
        

        out_root = Path(args.output_dir) / model_name_scale
        _ensure_dir(out_root)
        summary = {"videos": vids, "mode": args.mode, "scale": args.scale, "mean": mean_dict, "std": std_dict}
        with open(out_root / f"summary_{args.mode}.json", "w") as f: json.dump(summary, f, indent=2)
        print("\n===== Aggregate Across Videos =====")
        for k in COCO_STAT_KEYS:
            print(f"{k:>9}: mean={mean_dict.get(k, 0):.4f}  std={std_dict.get(k, 0):.4f}")

if __name__ == "__main__":
    main()