from pathlib import Path
import yaml

VIDEOS = ['001','003','005','006','007','008','009','011','012','013','014','015','016','017',
          '019','020','023','025','027','034','036','039','040','043','044','046','048','049',
          '050','051','053','054','055','056','058','059','060','066','067','068','069','070',
          '071','073','074','075','076','077','080','085','086','087','088','090','091','092',
          '093','094','095','098','099','105','108','110','112','114','115','116','117','118',
          '125','127','128','129','130','131','132','135','136','141','146','148','149','150',
          '152','154','156','158','159','160','161','164','167','169','170','171','172','175',
          '178','179']

# base dataset root (adjust only if your folder moves)
BASE = "/n/analyticsdata/thesis/Jacob_Justad/scenes100/scenes100"

OUT_DIR = Path("yamls")  # all YAMLs will be written here
OUT_DIR.mkdir(parents=True, exist_ok=True)

def make_yaml_pair_for_video(vid: str) -> tuple[Path, Path]:
    """Write two YAMLs: baseline (no fusion) and fusion=avg."""
    base_dict = {
        "train": f'{BASE}/images/{vid}/jpegs',
        "val":   f'{BASE}/annotation/{vid}/unmasked',

        "nc": 2,
        "names": {0: "person", 1: "vehicle"},

        "train_ann_file": f'/n/analyticsdata/thesis/Jacob_Justad/Baseline_100scenes_V3_labels/{vid}_detect_yolo11n_normal_COCO.json.gz',
        "val_ann_file":   f'{BASE}/annotation/{vid}/annotations.json',

        # no fusion baseline
        "fusion": {"enabled": False, "mode": "avg"},

        # keep background block present but disabled (trainer code checks include flag)
        "background": {
            "include": False,
            "folder": "NONE",
            "train_img": f'{BASE}/train_background/{vid}/inpaint',
            "val_img":   f'{BASE}/valid_background/{vid}/inpaint',
            "strategy": "nearest",
        },
    }

    fusion_dict = {
        **base_dict,
        # enable mid-fusion with average
        "fusion": {"enabled": True, "mode": "avg"},
        # turn on background pairing for 6-ch construction
        "background": {
            "include": True,
            "folder": "NONE",
            "train_img": f'{BASE}/train_background/{vid}/inpaint',
            "val_img":   f'{BASE}/valid_background/{vid}/inpaint',
            "strategy": "nearest",
        },
    }

    out_base = OUT_DIR / f"data_scene_YOLO11n_Baselinev3_{vid}_no_Fusion.yaml"
    out_fuse = OUT_DIR / f"data_scene_YOLO11n_Baselinev3_{vid}_Fusion.yaml"

    out_base.write_text(yaml.safe_dump(base_dict, sort_keys=False, default_flow_style=False))
    out_fuse.write_text(yaml.safe_dump(fusion_dict, sort_keys=False, default_flow_style=False))
    return out_base, out_fuse

if __name__ == "__main__":
    written = []
    for v in VIDEOS:
        base_path, fuse_path = make_yaml_pair_for_video(v)
        written.extend([base_path, fuse_path])
    print(f"Wrote {len(written)} YAMLs ({len(VIDEOS)} videos × 2) to {OUT_DIR.resolve()}")