import torch
import json
import gzip
from pathlib import Path
from PIL import Image
import os
import random
import numpy as np
import copy
import re
import bisect
from torch.utils.data import DataLoader
from ultralytics import YOLO
# Ultralytics imports
import cv2
import torch.optim as optim
from ultralytics.utils.torch_utils import one_cycle  
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.yolo.detect import DetectionValidator 
from ultralytics.utils import YAML
from ultralytics.data.build import build_dataloader
from ultralytics.data.utils import (
    HELP_URL,
    LOGGER,
    check_file_speeds,
    get_hash,
    img2label_paths,
    load_dataset_cache_file,
    save_dataset_cache_file,
    verify_image,
    verify_image_label,
)
DATASET_CACHE_VERSION = "1.0.3"
def save_chw2(img3, name):

    img3 = img3.float().clamp(0, 1).detach()
    arr = (img3[:3].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    Image.fromarray(arr).save("TEST - YOLO FUSION "+f"{name}")
def save_bgr(im_bgr: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)).save(path)

def chw_tensor_to_hwc_uint8(x3: torch.Tensor) -> np.ndarray:
    # x3: CHW (3,H,W), fp32/16 or uint8, usually 0..1
    assert isinstance(x3, torch.Tensor) and x3.ndim == 3 and x3.shape[0] >= 3
    x = x3[:3].detach().cpu()
    if x.dtype.is_floating_point:
        x = x.clamp(0, 1)
        x = (x * 255.0).round().byte()
    x = x.permute(1, 2, 0).contiguous().numpy()  # HWC, uint8
    return x

def save_chw_tensor_rgb(x3: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(chw_tensor_to_hwc_uint8(x3)).save(path)

def save_side_by_side_chw(lhs3: torch.Tensor, rhs3: torch.Tensor, path: Path):
    a = chw_tensor_to_hwc_uint8(lhs3)
    b = chw_tensor_to_hwc_uint8(rhs3)
    assert a.shape[:2] == b.shape[:2]
    panel = np.concatenate([a, b], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(path)


from ultralytics.nn.tasks import DetectionModel
import torch
import torch.nn.functional as F
class MidFusionDetectionModel(DetectionModel):
    """
    Run the shared backbone twice (RGB + BG), fuse features, then continue into neck/head.
    - Expects normal 3-ch model weights.
    - If input isn't 6-ch, falls back to the stock path.
    """
    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True, fusion=True, fusion_mode="sum"):
        self.fusion = bool(fusion)
        assert fusion_mode in {"sum", "avg"}
        self.fusion_mode = fusion_mode
        print("MID FUSION MODEL INITIALISED")

        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        # after super, yaml is available
        self.backbone_end = len(self.yaml.get("backbone", [])) - 1 # last backbone index

    def _fuse(self, a, b):
        return (a + b) if self.fusion_mode == "sum" else 0.5 * (a + b)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        # 1) Fallback for standard 3-ch (or fusion off)
        if (not self.fusion) or x.shape[1] != 6:
            return super()._predict_once(x, profile, visualize, embed)

        # --- bookkeeping
        L = len(self.model)
        y_img, y_bg = [None] * L, [None] * L
        dt, embeddings = [], []
        embed = frozenset(embed) if embed is not None else {-1}
        max_idx = max(embed)
        # --- split 6ch → (img, bg) and build your mask/bg stream
        x_img, x_bg = x[:, :3].contiguous(), x[:, 3:].contiguous()
        x_bg = (x_img - x_bg + 1) * 0.5  # keep 0..1
        _bg = x_bg.clamp(0, 1)

        vis_dir = Path('./VISZ_TEST')
        vis_dir.mkdir(parents=True, exist_ok=True)
        def _save_chw(img3, name):
            img3 = img3.detach().float().clamp(0, 1)
            arr = (img3[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            Image.fromarray(arr).save(vis_dir / f"{name}.jpg")

        _save_chw(x_img, f"00_fg_in")
        _save_chw(x_bg,  "01_bg_in")
        _save_chw(x[:, 3:].contiguous(),"02_bg_in" )
        #print(x_img.shape)



        # RUN BACKBONE TWICE
        for m in self.model[: self.backbone_end + 1]:
            # wire inputs per Ultralytics 'from' semantics
            if m.f != -1:
                xin_img = y_img[m.f] if isinstance(m.f, int) else [x_img if j == -1 else y_img[j] for j in m.f]
                xin_bg  = y_bg[m.f]  if isinstance(m.f, int) else [x_bg  if j == -1 else y_bg[j]  for j in m.f]
            else:
                xin_img, xin_bg = x_img, x_bg

            if profile:
                self._profile_one_layer(m, xin_img, dt)

            out_img = m(xin_img)
            out_bg  = m(xin_bg)

            if m.i in self.save:
                y_img[m.i] = out_img
                y_bg[m.i]  = out_bg

            # advance each branch (so '-1' points to previous output)
            x_img, x_bg = out_img, out_bg

        y_fused = [None] * L

        # fuse only where both branches cached a tensor 
        for i in range(self.backbone_end + 1):
            if y_img[i] is not None and y_bg[i] is not None:
                y_fused[i] = 0.5 * (y_img[i] + y_bg[i])  # AVG fusion
                if visualize:
                    from ultralytics.utils.plotting import feature_visualization
                    feature_visualization(y_fused[i], self.model[i].type, i, save_dir=visualize)
                if i in embed:
                    pooled = F.adaptive_avg_pool2d(y_fused[i], (1, 1)).squeeze(-1).squeeze(-1)
                    embeddings.append(pooled)

        # seed neck with fused last-backbone feature for '-1' connections
        x = 0.5 * (x_img + x_bg)

        # if all requested embeddings were in backbone, return them now
        if embeddings and max_idx <= self.backbone_end:
            return torch.unbind(torch.cat(embeddings, 1), dim=0)


            #neck
        for m in self.model[self.backbone_end + 1:]:
            if m.f != -1:
                if isinstance(m.f, int):
                    xin = y_fused[m.f]
                else:
                    # list inputs for things like Concat/Detect
                    xin = [x if j == -1 else y_fused[j] for j in m.f]
            else:
                xin = x

            if profile:
                self._profile_one_layer(m, xin, dt)

            x = m(xin)

            if m.i in self.save:
                y_fused[m.i] = x

            if visualize:
                from ultralytics.utils.plotting import feature_visualization
                feature_visualization(x, m.type, m.i, save_dir=visualize)

            if m.i in embed:
                pooled = F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
                embeddings.append(pooled)
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)

        return x




class MyCOCOYOLODataset(YOLODataset):
    """
    Custom YOLO dataset to load COCO-formatted annotations and optionally handle
    background images for 6-channel input.
    """
    def __init__(self, *args ,img_path,ann_file, background_folder=None,
                 include_background=False, background_strategy='nearest', **kwargs):
        

        self.img_path = Path(img_path)
        self.ann_file = ann_file
        self.include_background = include_background
        self.background_folder = Path(background_folder) if background_folder else None
        self.background_strategy = background_strategy
        self.prefix = kwargs.get('prefix', '')

        # 2. Pre-load the labels from your JSON to get the definitive file list.
        self.labels = self.get_labels()
        self.im_files = [lb["im_file"] for lb in self.labels]
        super().__init__(img_path=img_path, *args, **kwargs)


    @staticmethod
    def _digits_stem(name: str) -> int:
        """Helper function to extract frame number from a filename."""
        m = re.search(r'(\d+)', Path(name).stem)
        return int(m.group(1)) if m else -1

    def _build_background_map(self, samples: list) -> list:
        """
        Maps foreground images to background images using the 'nearest' or 'last' strategy.
        """
        print(f"Building background map with '{self.background_strategy}' strategy...")
        if not self.background_folder or not self.background_folder.exists():
            print(f"Warning: Background folder not found at {self.background_folder}")
            return samples

        bg_files = sorted(self.background_folder.glob("*.jpg"))
        if not bg_files:
            print(f"Warning: No background .jpg files found in {self.background_folder}")
            return samples

        bg_index, bg_paths = [], []
        for p in bg_files:
            k = self._digits_stem(p.name)
            if k >= 0:
                bg_index.append(k)
                bg_paths.append(str(p))

        if not bg_paths:
            print("Warning: Could not extract numeric stems from any background files.")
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

            if candidates:
                sample["bg_file"] = min(candidates, key=lambda t: t[0])[1]
            else:
                sample["bg_file"] = last_bg
        return samples

    def _labels_from_coco_json(self) -> list[dict]:
        ann_path = Path(self.ann_file)
        if not ann_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {ann_path}")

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
                    "height": int(per_img["height"]),
                })
                for obj in per_img.get("annotations", []):
                    x1, y1, x2, y2 = map(float, obj["bbox"])
                    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                    if bw > 0 and bh > 0:
                        annotations.append({
                            "id": ann_id, "image_id": img_id,
                            "category_id": int(obj["category_id"]),
                            "bbox": [x1, y1, bw, bh]
                        }); ann_id += 1
            coco_like = {"images": images, "annotations": annotations}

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
                bboxes.append([(x + w/2)/W, (y + h/2)/H, w/W, h/H])
                classes.append([float(cat_map.get(a['category_id'], 0))])

            final_labels_list.append({
                "im_file": str(im_file),
                "shape": (H, W),
                "cls": np.array(classes, dtype=np.float32) if classes else np.zeros((0, 1), np.float32),
                "bboxes": np.array(bboxes, dtype=np.float32) if bboxes else np.zeros((0, 4), np.float32),
                "segments": [],
                "keypoints": None,
                "normalized": True,
                "bbox_format": "xywh",
            })

        if self.include_background:
            final_labels_list = self._build_background_map(final_labels_list)
            final_labels_list = [lb for lb in final_labels_list if 'bg_file' in lb]

        return final_labels_list

    def cache_labels(self, path: Path = Path("./labels.cache")) -> dict:
        """Builds and saves a cache file from the COCO JSON annotations."""
        print("[MyCOCOYOLODataset] building cache from COCO JSON")
        labels = self._labels_from_coco_json()
        im_files = [lb["im_file"] for lb in labels]

        x = {
            "labels": labels,
            "results": (len(labels), 0, 0, 0, len(im_files)),
            "msgs": [],
            "version": DATASET_CACHE_VERSION,
        }
        label_sidecar = [str(self.ann_file)] * len(im_files)
        x["hash"] = get_hash(label_sidecar + im_files)

        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)

        return x

    def get_labels(self) -> list[dict]:
        """Loads labels from cache or calls cache_labels to build them."""
        cache_path = Path(self.img_path).with_suffix(".cache")
        try:
            cache = load_dataset_cache_file(cache_path)
            # self.im_files is set by the parent __init__ before this method is called.
            # We use it here for the hash check.
            label_sidecar = [str(self.ann_file)] * len(self.im_files)
            assert cache.get("version") == DATASET_CACHE_VERSION
            assert cache.get("hash") == get_hash(label_sidecar + self.im_files)
            labels = cache["labels"]
        except Exception:
            # If cache is invalid or doesn't exist, rebuild it.
            cache = self.cache_labels(cache_path)
            labels = cache["labels"]

        # Keep self.im_files in sync with the actual labels found.
        self.im_files = [lb["im_file"] for lb in labels]
        return labels

    def __getitem__(self, index: int) -> dict:
        """Overrides default method to handle optional 6-channel input."""
        if self.include_background and 'bg_file' in self.labels[index]:
            label = self.labels[index]

            # 1) Standard sample (Ultralytics loads BGR uint8 here)
            data_dict = self.get_image_and_label(index)   # HxWxC BGR uint8 in data_dict['img']

            # 2) Load background in BGR (IMPORTANT: match YOLO color order)
            bg_img = cv2.imread(label['bg_file'], cv2.IMREAD_COLOR)
            if bg_img is None:
                raise FileNotFoundError(f"Failed to read background image: {label['bg_file']}")


            # 4) Deep copy BEFORE transforms; swap image + im_file
            bg_data_dict = copy.deepcopy(data_dict)
            bg_data_dict['img'] = bg_img
            bg_data_dict['im_file'] = label['bg_file']
            
            # ---- DEBUG: save raw inputs (BGR→RGB for viewing)
            #print("testing")
            #dbg_dir = Path("TESST_YOLO_DATA") / Path(label['im_file']).stem
            #save_bgr(data_dict['img'], dbg_dir / "fg_before.jpg")
            #save_bgr(bg_img,            dbg_dir / "bg_before.jpg")

            # 5) Sync RNG so aug params are identical on FG and BG
            rng_state = (random.getstate(), np.random.get_state(), torch.get_rng_state())

            transformed_fg = self.transforms(data_dict)

            random.setstate(rng_state[0]); np.random.set_state(rng_state[1]); torch.set_rng_state(rng_state[2])
            transformed_bg = self.transforms(bg_data_dict)


            #save_chw_tensor_rgb(transformed_fg['img'][:3], dbg_dir / "fg_after.jpg")
            #save_chw_tensor_rgb(transformed_bg['img'][:3], dbg_dir / "bg_after.jpg")
            #save_side_by_side_chw(transformed_fg['img'][:3], transformed_bg['img'][:3],
            #                    dbg_dir / "after_side_by_side.jpg")

            # 6) Stack to 6 channels
            #get maskt

            #m_data = (transformed_fg['img'] -  transformed_bg['img'] +1 ) * 0.5
            #save_chw_tensor_rgb(m_data[:3], dbg_dir / "mg_after.jpg")


            final_img = torch.cat((transformed_fg['img'], transformed_bg['img']), dim=0)  # [6,H,W]
            transformed_fg['img'] = final_img

            return transformed_fg
        else:
            # Fall back to the standard, efficient method from the parent class.
            return super().__getitem__(index)






class CustomTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        """Overrides the default dataset creation to use MyCOCOYOLODataset for training."""

        bg = self.data.get("background", {}) or {}

        if mode == 'train':
            ann_file = self.data.get("train_ann_file")
            augment = False
            prefix = "train: "
            background_folder =bg.get("train_img", None)
        else:  # This will be 'val'
            ann_file = self.data.get("val_ann_file")
            augment = False
            prefix = "val: "
            background_folder =bg.get("val_img", None)
        
        return MyCOCOYOLODataset(
            img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=augment,
            hyp=self.args, rect=self.args.rect, cache=self.args.cache, prefix=prefix,
            ann_file=ann_file, include_background=bool(bg.get("include", False)),
            background_folder=background_folder,
            background_strategy=bg.get("strategy", "nearest"), data=self.data)

    def _setup_scheduler(self):
        """Initialize training learning rate scheduler."""
        # If lrf is set to 1.0, force constant learning rate
        if self.args.lrf == 1.0:
            self.lf = lambda x: 1.0  # Constant LR
        elif self.args.cos_lr:
            self.lf = one_cycle(1, self.args.lrf, self.epochs)
        else:
            self.lf = lambda x: max(1 - x / self.epochs, 0) * (1.0 - self.args.lrf) + self.args.lrf
        
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)
            
    def get_model(self, cfg: str | None = None, weights: str | None = None, verbose: bool = True):
        """
        If args.fusion is True -> return MidFusionDetectionModel (3-ch backbone, fusing mid-way).
        Else -> defer to the normal YOLO model via super().get_model(...)
        """
        fus = self.data.get("fusion", {}) or {}
        fusion_on = bool(fus.get("enabled", False))
        fusion_mode = fus.get("mode", "avg")

        import re
        if cfg:
            cfg_path = cfg
        elif weights and str(weights).endswith(".pt"):
            cfg_path = re.sub(r"\.pt$", ".yaml", str(weights))
        else:
            cfg_path = "yolo11n.yaml"
      
        if not fusion_on:
            return super().get_model(cfg=cfg, weights=weights, verbose=verbose)

        # --- Fusion path ---
        # cfg is passed in by the runner (see Ultralytics train flow), so you can use it directly.
        # Keep ch=3 so pretrained weights load cleanly; the forward splits 6-ch batches internally.
        print("MID FUSION MODEL INITIALISED")

        model = MidFusionDetectionModel(
            cfg=cfg,
            nc=self.data["nc"],
            ch=3,
            verbose=verbose and RANK == -1,
            fusion=True,
            fusion_mode=getattr(self.args, "fusion_mode", "avg"),
        )
        if weights:
            model.load(weights)
        return model
    def validate(self):
        """
        Overrides the base Trainer's validate method to use mAP50-95 as the fitness score.
        """
        # 1. Run the standard validation (which uses the DetectionValidator)

        metrics, default_fitness = super().validate()
        
        # 2. Get your desired metric, mAP50-95, from the results
        #    Use .get() for safety, defaulting to 0.0 if the key doesn't exist
        map50_95 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
        
        # 3. Overwrite the trainer's fitness attribute with your score
        self.fitness = map50_95
        
        # 4. Return the metrics and your new fitness score
        #    The training loop will now use this self.fitness to check for "best.pt"
        return metrics, self.fitness
    

# mid_epoch_val_log_and_save.py
from collections import OrderedDict
from pathlib import Path
from ultralytics.utils import RANK
from ultralytics.utils.callbacks import tensorboard as tb  # Ultralytics' built-in TB writer

N = 10 

def mid_epoch_val_log_and_save(trainer):
    if not hasattr(trainer, "_batches_seen"):
        trainer._batches_seen = 0
    trainer._batches_seen += 1
    
    # Only run every N batches 
    if trainer._batches_seen % N != 0 or RANK not in {-1, 0}:
        return


    train_box, train_cls, train_dfl = float('nan'), float('nan'), float('nan')
    train_total = float('nan')

    if hasattr(trainer, 'loss_items'):
        # trainer.loss_items   [box, cls, dfl]
        items = trainer.loss_items.detach().cpu().tolist()
        if len(items) >= 3:
            train_box, train_cls, train_dfl = items[0], items[1], items[2]
            train_total = train_box + train_cls + train_dfl

    was_training = trainer.model.training
    try:
        # metrics is a dict like {'metrics/mAP50(B)': 0.xxx, 'val/box_loss': 1.23, ...}
        metrics, fitness = trainer.validate() 
    finally:
        trainer.model.train(was_training)
    val_box = metrics.get("val/box_loss", 0.0)
    val_cls = metrics.get("val/cls_loss", 0.0)
    val_dfl = metrics.get("val/dfl_loss", 0.0)
    val_total = val_box + val_cls + val_dfl

    if not Path(trainer.csv).exists():
        lr_cols = OrderedDict((f"lr/pg{i}", float(g.get("lr", 0.0)))
                              for i, g in enumerate(trainer.optimizer.param_groups))

        seed = OrderedDict()
        # Training losses
        seed["train/box_loss"] = train_box
        seed["train/cls_loss"] = train_cls
        seed["train/dfl_loss"] = train_dfl
        
        # Detection metrics
        seed["metrics/precision(B)"] = float(metrics.get("metrics/precision(B)", float("nan")))
        seed["metrics/recall(B)"]    = float(metrics.get("metrics/recall(B)", float("nan")))
        seed["metrics/mAP50(B)"]     = float(metrics.get("metrics/mAP50(B)", float("nan")))
        seed["metrics/mAP50-95(B)"]  = float(metrics.get("metrics/mAP50-95(B)", float("nan")))
        
        # Validation losses
        seed["val/box_loss"] = val_box
        seed["val/cls_loss"] = val_cls
        seed["val/dfl_loss"] = val_dfl
        
        # Learning rates
        seed.update(lr_cols)

        trainer.save_metrics(seed)
        print(f"📄 Primed {trainer.csv} with mid-epoch data.")


    if getattr(tb, "WRITER", None):
        # Add standard metrics
        scalars = {f"mid_val/{k}": float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        scalars["mid_val/fitness"] = float(fitness)
        
        # Add Calculated Total Validation Loss
        scalars["mid_val/total_loss"] = float(val_total)

        # Add Training Losses
        scalars["mid_train/box_loss"] = train_box
        scalars["mid_train/cls_loss"] = train_cls
        scalars["mid_train/dfl_loss"] = train_dfl
        scalars["mid_train/total_loss"] = train_total

        tb._log_scalars(scalars, step=trainer._batches_seen)

    #
    trainer.metrics = metrics                
    trainer.fitness = float(fitness)         
    if trainer.best_fitness is None or trainer.fitness > trainer.best_fitness:
        trainer.best_fitness = trainer.fitness
    trainer.save_model()


#videos = ['001', '003', '005', '006', '007', '008', '009', '011', '012', '013', '014', '015', '016', '017', '019', '020', '023', '025', '027', '034', '036', '039', '040', '043', '044', '046', '048', '049', '050', '051', '053', '054', '055', '056', '058', '059', '060', '066', '067', '068', '069', '070', '071', '073', '074', '075', '076', '077', '080', '085', '086', '087', '088', '090', '091', '092', '093', '094', '095', '098', '099', '105', '108', '110', '112', '114', '115', '116', '117', '118', '125', '127', '128', '129', '130', '131', '132', '135', '136', '141', '146', '148', '149', '150', '152', '154', '156', '158', '159', '160', '161', '164', '167', '169', '170', '171', '172', '175', '178', '179']
#videos = ['090']
videos = ['058', '059', '060', '066', '067', '068', '069', '070', '071', '073', '074', '075', '076', '077', '080', '085', '086', '087', '088', '090', '091', '092', '093', '094', '095', '098', '099', '105', '108', '110', '112', '114', '115', '116', '117', '118', '125', '127', '128', '129', '130', '131', '132', '135', '136', '141', '146', '148', '149', '150', '152', '154', '156', '158', '159', '160', '161', '164', '167', '169', '170', '171', '172', '175', '178', '179']
#
if __name__ == '__main__':


    scales = ['n','s','m','l']
    model_type = 'yolo11'
    scales = ["n"]
    type_mode = ["Fusion"]
   # --- New parameters for your experiments ---
    resolutions = [640]
    # We use 11 (from your original code) for "frozen" and 0 for "not frozen"
    freeze_options = [11]

    for vid in videos:
        for model_scale in scales:
            for t_mode in type_mode:
                # --- Add new loops for resolution and freeze state ---
                for res in resolutions:
                    for frz in freeze_options:       
                        model_sname = model_type + model_scale
                        model = YOLO(model_type + model_scale + '.pt')
                        model.add_callback("on_train_batch_end", mid_epoch_val_log_and_save)
                        data_path = Path("yamls") / f"data_scene_YOLO11{model_scale}_Baselinev3_{vid}_{t_mode}.yaml"
                        run_name = f'{model_sname}_{vid}_{t_mode}_imgsz{res}_frz{frz}'
                        print(f"\n--- Starting Run: {run_name} ---")
                        # ---

                        results = model.train(
                            data=str(data_path),
                            project='/n/analyticsdata/thesis/Jacob_Justad/Yolo_Baseline_v3_runs',
                            name=run_name,  
                            epochs=2,
                            batch=12,
                            imgsz=res,      
                            device='0',
                            warmup_epochs=0,
                            amp=False,
                            pretrained=True,
                            trainer=CustomTrainer,
                            optimizer='AdamW',
                            lr0=0.0001,
                            #custom trigger for constatn learning_rate
                            lrf=1,
                            conf=0.5,
                            workers=0,
                            plots=True,
                            augment=False, # adapted
                            hsv_h=0.0,
                            hsv_s=0.0,
                            hsv_v=0.0,
                            degrees=0.0,
                            translate=0.0,
                            scale=0.0,
                            shear=0.0,
                            perspective=0.0,
                            flipud=0.0,
                            fliplr=0.0,
                            mosaic=0.0,
                            mixup=0.0,
                            copy_paste=0.0,
                            freeze=frz,   
                        )