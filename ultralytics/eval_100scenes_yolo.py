import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import copy
import sys
import cv2
import re
import bisect
import gzip
import random

# Ultralytics imports
from ultralytics import YOLO
from ultralytics.utils.ops import scale_boxes
from ultralytics.nn.tasks import DetectionModel
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import get_hash, save_dataset_cache_file, load_dataset_cache_file

# COCO Tools
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# =================================================================================
# == 1. CLASS DEFINITIONS (MidFusion & Dataset)
# =================================================================================

class MidFusionDetectionModel(DetectionModel):
    """
    Run the shared backbone twice (RGB + BG), fuse features, then continue into neck/head.
    """
    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True, fusion=True, fusion_mode="avg"):
        self.fusion = bool(fusion)
        assert fusion_mode in {"sum", "avg"}
        self.fusion_mode = fusion_mode

        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.backbone_end = len(self.yaml.get("backbone", [])) - 1

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        # Fallback for standard 3-ch (or fusion off)
        if (not self.fusion) or x.shape[1] != 6:
            return super()._predict_once(x, profile, visualize, embed)

        L = len(self.model)
        y_img, y_bg = [None] * L, [None] * L
        embed = frozenset(embed) if embed is not None else {-1}

        x_img, x_bg = x[:, :3].contiguous(), x[:, 3:].contiguous()

        # Preprocessing BG
        x_bg = (x_img - x_bg + 1) * 0.5

        # RUN BACKBONE TWICE
        for m in self.model[: self.backbone_end + 1]:
            if m.f != -1:
                xin_img = y_img[m.f] if isinstance(m.f, int) else [x_img if j == -1 else y_img[j] for j in m.f]
                xin_bg  = y_bg[m.f]  if isinstance(m.f, int) else [x_bg  if j == -1 else y_bg[j]  for j in m.f]
            else:
                xin_img, xin_bg = x_img, x_bg

            out_img = m(xin_img)
            out_bg  = m(xin_bg)

            if m.i in self.save:
                y_img[m.i] = out_img
                y_bg[m.i]  = out_bg
            x_img, x_bg = out_img, out_bg

        y_fused = [None] * L

        # FUSE
        for i in range(self.backbone_end + 1):
            if y_img[i] is not None and y_bg[i] is not None:
                y_fused[i] = 0.5 * (y_img[i] + y_bg[i])

        x = 0.5 * (x_img + x_bg)

        # NECK / HEAD
        for m in self.model[self.backbone_end + 1:]:
            if m.f != -1:
                if isinstance(m.f, int):
                    xin = y_fused[m.f]
                else:
                    xin = [x if j == -1 else y_fused[j] for j in m.f]
            else:
                xin = x
            x = m(xin)
            if m.i in self.save:
                y_fused[m.i] = x

        return x


DATASET_CACHE_VERSION = "1.0.3"

class MyCOCOYOLODataset(YOLODataset):
    """
    Custom YOLO dataset to load COCO-formatted annotations and handle background images.
    """
    def __init__(self, *args, img_path, ann_file, background_folder=None,
                 include_background=False, background_strategy='nearest', **kwargs):

        self.img_path = Path(img_path)
        self.ann_file = ann_file
        self.include_background = include_background
        self.background_folder = Path(background_folder) if background_folder else None
        self.background_strategy = background_strategy
        self.prefix = kwargs.get('prefix', '')

        self.labels = self.get_labels()
        self.im_files = [lb["im_file"] for lb in self.labels]
        super().__init__(img_path=img_path, *args, **kwargs)

    @staticmethod
    def _digits_stem(name: str) -> int:
        m = re.search(r'(\d+)', Path(name).stem)
        return int(m.group(1)) if m else -1

    def _build_background_map(self, samples: list) -> list:
        if not self.background_folder or not self.background_folder.exists():
            return samples
        bg_files = sorted(self.background_folder.glob("*.jpg"))
        if not bg_files:
            return samples

        bg_index, bg_paths = [], []
        for p in bg_files:
            k = self._digits_stem(p.name)
            if k >= 0:
                bg_index.append(k)
                bg_paths.append(str(p))
        if not bg_paths:
            return samples
        last_bg = bg_paths[-1]

        for sample in samples:
            base = Path(sample["im_file"]).name
            k = self._digits_stem(base)
            if self.background_strategy == "last" or k < 0:
                sample["bg_file"] = last_bg
                continue
            pos = bisect.bisect_left(bg_index, k)
            candidates = []
            if pos < len(bg_index):
                candidates.append((abs(bg_index[pos] - k), bg_paths[pos]))
            if pos > 0:
                candidates.append((abs(bg_index[pos - 1] - k), bg_paths[pos - 1]))
            sample["bg_file"] = min(candidates, key=lambda t: t[0])[1] if candidates else last_bg
        return samples

    def _labels_from_coco_json(self) -> list[dict]:
        ann_path = Path(self.ann_file)
        if ann_path.suffix == ".gz":
            with gzip.open(ann_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            with open(ann_path, "r") as f:
                data = json.load(f)

        if isinstance(data, dict) and "images" in data:
            coco_like = data
        else:
            images, annotations, ann_id = [], [], 1
            for img_id, per_img in enumerate(data, start=1):
                images.append({
                    "id": img_id,
                    "file_name": Path(per_img["file_name"]).name,
                    "width": int(per_img["width"]),
                    "height": int(per_img["height"])
                })
                for obj in per_img.get("annotations", []):
                    x1, y1, x2, y2 = map(float, obj["bbox"])
                    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                    if bw > 0 and bh > 0:
                        annotations.append({
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": int(obj["category_id"]),
                            "bbox": [x1, y1, bw, bh]
                        })
                        ann_id += 1
            coco_like = {"images": images, "annotations": annotations}

        # Build stable category mapping from observed category_ids
        cat_ids = sorted({a["category_id"] for a in coco_like.get("annotations", [])})
        cat_map = {cid: i for i, cid in enumerate(cat_ids)}

        images_map = {img['id']: img for img in coco_like['images']}
        ann_map = {img_id: [] for img_id in images_map}
        for ann in coco_like.get('annotations', []):
            ann_map[ann['image_id']].append(ann)

        final_labels_list = []
        img_root = Path(self.img_path)
        for img_id, img_info in images_map.items():
            im_file = img_root / img_info['file_name']
            if not im_file.exists():
                continue
            W, H = int(img_info['width']), int(img_info['height'])
            anns = ann_map.get(img_id, [])
            bboxes, classes = [], []

            for a in anns:
                x, y, w, h = a['bbox']
                if w <= 0 or h <= 0:
                    continue

                cid = a['category_id']
                if cid not in cat_map:
                    continue  # avoid silent default-to-0

                bboxes.append([(x + w / 2) / W, (y + h / 2) / H, w / W, h / H])
                classes.append([float(cat_map[cid])])

            final_labels_list.append({
                "im_file": str(im_file),
                "shape": (H, W),
                "cls": np.array(classes, dtype=np.float32) if classes else np.zeros((0, 1), np.float32),
                "bboxes": np.array(bboxes, dtype=np.float32) if bboxes else np.zeros((0, 4), np.float32),
                "normalized": True,
                "bbox_format": "xywh",
                "segments": [],
                "keypoints": None
            })

        if self.include_background:
            final_labels_list = self._build_background_map(final_labels_list)
            final_labels_list = [lb for lb in final_labels_list if 'bg_file' in lb]
        return final_labels_list

    def get_labels(self) -> list[dict]:
        cache_path = Path(self.img_path).with_suffix(".cache")
        try:
            cache = load_dataset_cache_file(cache_path)
            label_sidecar = [str(self.ann_file)] * len(self.im_files)
            if cache.get("version") != DATASET_CACHE_VERSION or cache.get("hash") != get_hash(label_sidecar + self.im_files):
                raise Exception("Cache outdated")
            labels = cache["labels"]
        except Exception:
            labels = self.cache_labels(cache_path)["labels"]
        self.im_files = [lb["im_file"] for lb in labels]
        return labels

    def cache_labels(self, path: Path = Path("./labels.cache")) -> dict:
        labels = self._labels_from_coco_json()
        im_files = [lb["im_file"] for lb in labels]
        x = {"labels": labels, "version": DATASET_CACHE_VERSION, "hash": get_hash([str(self.ann_file)] * len(im_files) + im_files)}
        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x

    def __getitem__(self, index: int) -> dict:
        if self.include_background and 'bg_file' in self.labels[index]:
            label = self.labels[index]
            data_dict = self.get_image_and_label(index)
            bg_img = cv2.imread(label['bg_file'], cv2.IMREAD_COLOR)
            bg_data_dict = copy.deepcopy(data_dict)
            bg_data_dict['img'] = bg_img

            rng_state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            transformed_fg = self.transforms(data_dict)
            random.setstate(rng_state[0])
            np.random.set_state(rng_state[1])
            torch.set_rng_state(rng_state[2])
            transformed_bg = self.transforms(bg_data_dict)

            final_img = torch.cat((transformed_fg['img'], transformed_bg['img']), dim=0)
            transformed_fg['img'] = final_img
            return transformed_fg
        else:
            return super().__getitem__(index)


# =================================================================================
# == 2. HELPER FUNCTIONS
# =================================================================================

COCO_STAT_KEYS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
                  "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]

def _stats_to_dict(stats_arr: np.ndarray) -> dict:
    return {k: float(stats_arr[i]) if i < len(stats_arr) else float('nan') for i, k in enumerate(COCO_STAT_KEYS)}

def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def xyxy_to_xywh(b):
    x1, y1, x2, y2 = b
    return [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))]

def _xywh_to_xyxy(b):
    x, y, w, h = map(float, b)
    return [x, y, x + w, y + h]

def _box_iou_numpy(box1, box2):
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    lt = np.maximum(box1[:, None, :2], box2[:, :2])
    rb = np.minimum(box1[:, None, 2:], box2[:, 2:])
    wh = (rb - lt).clip(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    return inter / (union + 1e-6)

def calculate_per_class_metrics(coco_gt, coco_dt):
    per_class_ap = {}
    per_class_ap50 = {}
    cat_ids = sorted(coco_gt.getCatIds())
    for cat_id in cat_ids:
        cat_info = coco_gt.loadCats(cat_id)
        cat_name = cat_info[0]['name'] if cat_info else str(cat_id)

        coco_eval_cat = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval_cat.params.catIds = [cat_id]

        import io
        original_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            coco_eval_cat.evaluate()
            coco_eval_cat.accumulate()
            coco_eval_cat.summarize()
            ap_val = float(coco_eval_cat.stats[0])
            ap50_val = float(coco_eval_cat.stats[1])
            per_class_ap[cat_name] = ap_val if ap_val >= 0 else 0.0
            per_class_ap50[cat_name] = ap50_val if ap50_val >= 0 else 0.0
        except Exception:
            per_class_ap[cat_name] = float('nan')
            per_class_ap50[cat_name] = float('nan')
        finally:
            sys.stdout = original_stdout

    return per_class_ap, per_class_ap50

def calculate_confusion_matrix(coco_gt, coco_dt, iou_thresh=0.5):
    cat_ids = sorted(coco_gt.getCatIds())
    cat2idx = {c: i for i, c in enumerate(cat_ids)}
    idx2name = {i: coco_gt.loadCats(c)[0]['name'] for c, i in cat2idx.items()}
    num_classes = len(cat_ids)

    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)
    img_ids = sorted(coco_gt.getImgIds())

    for img_id in img_ids:
        ann_ids = coco_gt.getAnnIds(imgIds=img_id)
        anns = coco_gt.loadAnns(ann_ids)
        gt_boxes = [_xywh_to_xyxy(a['bbox']) for a in anns if 'bbox' in a]
        gt_classes = [cat2idx.get(a['category_id'], -1) for a in anns if 'bbox' in a]

        gt_boxes = np.array(gt_boxes) if gt_boxes else np.empty((0, 4))
        gt_classes = np.array(gt_classes, dtype=int)
        gt_matched = np.zeros(len(gt_classes), dtype=bool)

        dt_anns = coco_dt.getAnnIds(imgIds=img_id)
        dt_anns = sorted(coco_dt.loadAnns(dt_anns), key=lambda x: x['score'], reverse=True)
        dt_boxes = [_xywh_to_xyxy(d['bbox']) for d in dt_anns]
        dt_classes = [cat2idx.get(d['category_id'], -1) for d in dt_anns]

        dt_boxes = np.array(dt_boxes) if dt_boxes else np.empty((0, 4))
        dt_classes = np.array(dt_classes, dtype=int)

        if len(dt_boxes) == 0:
            for g_cls in gt_classes:
                if g_cls != -1:
                    matrix[g_cls, num_classes] += 1
            continue
        if len(gt_boxes) == 0:
            for d_cls in dt_classes:
                if d_cls != -1:
                    matrix[num_classes, d_cls] += 1
            continue

        ious = _box_iou_numpy(dt_boxes, gt_boxes)

        for i, dt_cls in enumerate(dt_classes):
            if dt_cls == -1:
                continue
            max_iou = -1.0
            best_gt_idx = -1
            if ious.shape[1] > 0:
                best_gt_idx = np.argmax(ious[i])
                max_iou = ious[i, best_gt_idx]

            if max_iou >= iou_thresh and not gt_matched[best_gt_idx]:
                gt_cls = gt_classes[best_gt_idx]
                matrix[gt_cls, dt_cls] += 1
                gt_matched[best_gt_idx] = True
            else:
                matrix[num_classes, dt_cls] += 1

        for i, gt_cls in enumerate(gt_classes):
            if not gt_matched[i] and gt_cls != -1:
                matrix[gt_cls, num_classes] += 1

    return matrix, idx2name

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
    if mask_bool is None:
        return False
    x1, y1, x2, y2 = b
    H, W = mask_bool.shape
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
            if 'score' in a:
                label += f": {a['score']:.2f}"
            drw.text((x1 + 5, y1 + 5), label, fill=color)
    return out

def _overlay_mask(img: Image.Image, mask_bool: np.ndarray | None, alpha=0.3):
    if mask_bool is None:
        return img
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
        return
    gts_xyxy = [{'bbox': _xywh_to_xyxy(g['bbox']), 'category_id': int(g['category_id'])} for g in gt_xywh_list]
    dets_xyxy = [{'bbox': d['bbox'], 'category_id': int(d['category_id']), 'score': float(d['score'])} for d in det_xyxy_list]

    img_gt = _draw_boxes(_overlay_mask(base.copy(), mask_bool), gts_xyxy, color=(0, 255, 0))
    img_gt.save(str(Path(out_dir) / f"{stem}_GT_masked.jpg"))
    img_dt = _draw_boxes(_overlay_mask(base.copy(), mask_bool), dets_xyxy, color=(255, 215, 0))
    img_dt.save(str(Path(out_dir) / f"{stem}_DET_masked.jpg"))


@torch.no_grad()
def evaluate_one_video(args, model: YOLO, device, vid: str) -> dict:
    model_name_scale = f"{args.model_type}{args.scale}_{args.conf_thresh}"
    root = Path(args.scenes100_path)
    ann_file_valid = root / "annotation" / vid / "annotations.json"
    if not ann_file_valid.exists():
        raise FileNotFoundError(f"Missing: {ann_file_valid}")

    with open(ann_file_valid, 'r') as f:
        data = json.load(f)

    images, annotations, ann_id = [], [], 1
    for img_idx, per_img in enumerate(data, start=1):
        images.append({
            "id": img_idx,
            "file_name": Path(per_img["file_name"]).name,
            "width": int(per_img["width"]),
            "height": int(per_img["height"]),
        })
        for obj in per_img.get("annotations", []):
            x1, y1, x2, y2 = map(float, obj["bbox"])
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if bw > 0 and bh > 0:
                annotations.append({
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": int(obj["category_id"]),
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                })
                ann_id += 1

    categories = [{'id': 0, 'name': 'person'}, {'id': 1, 'name': 'vehicle'}]
    coco_like_data = {"images": images, "annotations": annotations, "categories": categories}

    coco_gt = COCO()
    coco_gt.dataset = coco_like_data
    coco_gt.createIndex()

    print("GT cats:", {c["id"]: c["name"] for c in coco_gt.dataset["categories"]})
    print("Unique GT annotation category_ids:", sorted({a["category_id"] for a in coco_gt.dataset["annotations"]}))

    filename_to_id_map = {img['file_name']: img['id'] for img in coco_gt.dataset['images']}
    id_to_shape_map = {img['id']: (img['height'], img['width']) for img in coco_gt.dataset['images']}

    first_img_info = coco_gt.loadImgs(next(iter(coco_gt.imgs)))[0]
    mask_bool = load_video_mask(root, vid, int(first_img_info["width"]), int(first_img_info["height"]))

    # --- Statistics ---
    total_frames = len(images)
    total_gt = len(coco_gt.getAnnIds())
    print(total_gt)
    gt_per_class = {}
    for cat_id in coco_gt.getCatIds():
        cat_name = coco_gt.loadCats(cat_id)[0]['name']
        count = len(coco_gt.getAnnIds(catIds=[cat_id]))
        gt_per_class[cat_name] = count

    img_path = root / "annotation" / vid / "unmasked"
    dset = MyCOCOYOLODataset(
        img_path=img_path, ann_file=ann_file_valid, imgsz=args.imgsz,
        batch_size=args.batch_size, augment=False,
        include_background=(args.mode == 'Fusion'),
        background_folder=root / "valid_background" / vid / "inpaint",
        background_strategy='nearest',
        prefix=f"val_{vid}: ", data={'channels': 3}
    )
    if len(dset) == 0:
        raise ValueError(f"Dataset for video {vid} is empty.")
    loader = DataLoader(dset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=dset.collate_fn)

    # For remap mode
    model_names_inv = {v: k for k, v in model.names.items()} if hasattr(model, "names") and isinstance(model.names, dict) else {}
    yolo_person_idx = model_names_inv.get("person", -1)
    vehicle_class_names = ["car", "bus", "truck"]
    yolo_vehicle_indices = {model_names_inv.get(n, -1) for n in vehicle_class_names if n in model_names_inv}
    yolo_vehicle_indices.discard(-1)

    print("Model names:", getattr(model, "names", None))
    if args.remap_to_2class:
        print("✅ Remapping enabled (person=0, vehicle=1).")
    else:
        print("✅ Using model outputs as-is.")
        if args.swap_01:
            print("✅ swap_01 enabled: swapping detection class ids 0<->1 (and keeping only classes 0/1).")

    results_coco_fmt = []
    for batch in tqdm(loader, desc=f"Evaluating Video {vid}"):
        img_tensors = batch['img'].to(device).float() / 255.0

        image_ids_in_batch = [filename_to_id_map.get(Path(f).name) for f in batch['im_file']]
        original_filepaths = batch['im_file']

        predictions = model.predict(source=img_tensors, conf=args.conf_thresh, device=device, verbose=False, embed=None)

        for j, (result, image_id) in enumerate(zip(predictions, image_ids_in_batch)):
            if image_id is None:
                continue

            original_h, original_w = id_to_shape_map[image_id]
            scores = result.boxes.conf.cpu().numpy()
            original_labels = result.boxes.cls.cpu().numpy().astype(int)
            boxes_in_resized_space = result.boxes.xyxy.cpu().clone()
            boxes_absolute = scale_boxes((args.imgsz, args.imgsz), boxes_in_resized_space, (original_h, original_w)).numpy()

            if args.swap_01:
                u = np.unique(original_labels)
                if not np.all(np.isin(u, [0, 1])):
                    print(f"⚠️ swap_01 enabled but model produced non-(0/1) classes: {u[:20]} (showing up to 20).")

            if args.remap_to_2class:
                remapped_labels = np.full_like(original_labels, -1, dtype=int)
                if yolo_person_idx != -1:
                    remapped_labels[original_labels == yolo_person_idx] = 0
                if len(yolo_vehicle_indices) > 0:
                    remapped_labels[np.isin(original_labels, list(yolo_vehicle_indices))] = 1

                keep_mask = (remapped_labels != -1)
                final_scores = scores[keep_mask]
                final_labels = remapped_labels[keep_mask]
                final_boxes = boxes_absolute[keep_mask]
            else:
                final_scores = scores
                final_labels = original_labels.copy()
                final_boxes = boxes_absolute

                # Optional swap of 0<->1 when NOT remapping
                if args.swap_01:
                    keep_mask = np.isin(final_labels, [0, 1])
                    final_scores = final_scores[keep_mask]
                    final_boxes = final_boxes[keep_mask]
                    final_labels = final_labels[keep_mask]
                    final_labels = 1 - final_labels  # swap 0<->1

            if mask_bool is not None:
                mask_keep_mask = np.array([not bbox_corners_in_mask(b, mask_bool) for b in final_boxes], dtype=bool)
                final_scores = final_scores[mask_keep_mask]
                final_labels = final_labels[mask_keep_mask]
                final_boxes = final_boxes[mask_keep_mask]

            if args.save_viz:
                current_img_path = original_filepaths[j]
                gt_ann_ids = coco_gt.getAnnIds(imgIds=image_id)
                gt_anns = coco_gt.loadAnns(gt_ann_ids)
                det_list = [{'bbox': box, 'category_id': label, 'score': score}
                            for box, label, score in zip(final_boxes, final_labels, final_scores)]
                viz_out_dir = Path(args.viz_dir) / model_name_scale / vid
                save_gt_and_det_visuals_with_mask(current_img_path, mask_bool, gt_anns, det_list, viz_out_dir, Path(current_img_path).stem)

            for s, c, b in zip(final_scores, final_labels, final_boxes):
                results_coco_fmt.append({
                    "image_id": image_id,
                    "category_id": int(c),
                    "bbox": xyxy_to_xywh(b),
                    "score": float(s)
                })

    print(f"[eval:{vid}] Found {len(results_coco_fmt)} detections, {total_gt} GTs.")

    per_class_ap = {}
    per_class_ap50 = {}
    conf_matrix = None
    matrix_names = {}

    if not results_coco_fmt:
        stats = np.full(12, np.nan)
        metrics = _stats_to_dict(stats)
    else:
        if 'info' not in coco_gt.dataset:
            coco_gt.dataset['info'] = {}
        if 'licenses' not in coco_gt.dataset:
            coco_gt.dataset['licenses'] = []
        coco_dt = coco_gt.loadRes(results_coco_fmt)

        print("Unique DT category_ids:", sorted({d["category_id"] for d in results_coco_fmt}))

        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        # If GT is only [0,1], ensure we evaluate those cat IDs
        coco_eval.params.catIds = [0, 1]
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        stats = coco_eval.stats
        metrics = _stats_to_dict(stats)

        per_class_ap, per_class_ap50 = calculate_per_class_metrics(coco_gt, coco_dt)
        conf_matrix, matrix_names = calculate_confusion_matrix(coco_gt, coco_dt)

    out_dir = Path(args.output_dir) / model_name_scale / vid
    _ensure_dir(out_dir)
    with open(out_dir / f"detections_{vid}.json", "w") as f:
        json.dump(results_coco_fmt, f)

    metrics_to_save = {
        "video_id": vid,
        "total_frames": total_frames,
        "total_ground_truth": total_gt,
        "ground_truth_per_class": gt_per_class,
        "num_detections": len(results_coco_fmt),
        "metrics": metrics,
        "per_class_ap": per_class_ap,
        "per_class_ap50": per_class_ap50,
        "confusion_matrix": conf_matrix.tolist() if conf_matrix is not None else [],
        "matrix_labels": list(matrix_names.values()) + ["background"] if matrix_names else []
    }
    with open(out_dir / f"metrics_{vid}.json", "w") as f:
        json.dump(metrics_to_save, f, indent=2)

    return {
        "stats": stats,
        "metrics": metrics,
        "per_class_ap": per_class_ap,
        "per_class_ap50": per_class_ap50,
        "confusion_matrix": conf_matrix,
        "matrix_names": matrix_names
    }


# =================================================================================
# == 3. MAIN EVALUATION LOOP
# =================================================================================

@torch.no_grad()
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
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf_thresh", type=float, default=0.01)
    ap.add_argument("--remap_to_2class", action="store_true", default=False)
    ap.add_argument("--swap_01", action="store_true", default=False,
                    help="Swap detection class ids 0<->1 (only meaningful if model outputs classes 0/1).")
    ap.add_argument("--output_dir", type=str, default="eval_results_yolo640_Base")
    ap.add_argument("--save_viz", action="store_true")
    ap.add_argument("--viz_dir", type=str, default="viz_yol_TESTSTST")
    ap.add_argument("--model_type", type=str, default="yolo11", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")

    vids = sorted(list(set(['001', '003', '005']))) if args.video_id.lower() == "all" else [v.strip() for v in args.video_id.split(",")]
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {args.checkpoint}")

    print(f"✅ Preparing model for mode: {args.mode}")

    # =====================================================================
    # === MANUALLY INSTANTIATE AND LOAD MIDFUSION MODEL ===
    # =====================================================================
    if args.mode == 'Fusion':
        sys.modules['__main__'].MidFusionDetectionModel = MidFusionDetectionModel

        model_yaml = f"{args.model_type}{args.scale}.yaml"
        print(f"   -> Using config: {model_yaml}")

        print(f"   -> Loading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

        if 'model' in ckpt:
            ckpt_model = ckpt['model']
            state_dict = ckpt_model.state_dict() if hasattr(ckpt_model, 'state_dict') else ckpt_model
            if hasattr(ckpt_model, 'names'):
                names = ckpt_model.names
                nc = len(names)
            else:
                dummy = YOLO(model_yaml)
                names = dummy.model.names
                nc = dummy.model.nc
        else:
            state_dict = ckpt
            dummy = YOLO(model_yaml)
            names = dummy.model.names
            nc = dummy.model.nc

        print(f"   -> Instantiating MidFusionDetectionModel (nc={nc})...")
        custom_model = MidFusionDetectionModel(
            cfg=model_yaml,
            ch=3,
            nc=nc,
            verbose=False,
            fusion=True
        ).to(device)

        try:
            custom_model.load_state_dict(state_dict)
        except Exception:
            print("   ⚠️ Strict loading failed. Retrying with strict=False...")
            custom_model.load_state_dict(state_dict, strict=False)

        model = YOLO(model_yaml)
        model.model = custom_model
        model.model.names = names

    else:
        print(f"✅ Loading standard model: {args.checkpoint}")
        model = YOLO(args.checkpoint)

    model_name_scale = f"{args.model_type}{args.scale}_{args.conf_thresh}"
    all_stats = []

    for vid in vids:
        print(f"\n--- Video: {vid} ---")
        res = evaluate_one_video(args, model, device, vid)
        all_stats.append(res["stats"])

    if len(all_stats) > 0:
        M = np.stack(all_stats, axis=0)
        mean_dict = _stats_to_dict(np.nanmean(M, axis=0))
        print("\n===== Aggregate Across Videos =====")
        for k in COCO_STAT_KEYS:
            print(f"{k:>9}: mean={mean_dict.get(k, 0):.4f}")


if __name__ == "__main__":
    main()
