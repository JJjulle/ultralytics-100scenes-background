import argparse
import time
import sys
import torch
import numpy as np

# Ultralytics imports
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.nms import non_max_suppression

# ==============================================================================
# 1. YOUR CUSTOM CLASS (Required to load the checkpoint correctly)
# ==============================================================================
class MidFusionDetectionModel(DetectionModel):
    """
    Run the shared backbone twice (RGB + BG), fuse features, then continue into neck/head.
    """
    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True, fusion=True, fusion_mode="avg"):
        self.fusion = bool(fusion)
        self.fusion_mode = fusion_mode
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.backbone_end = len(self.yaml.get("backbone", [])) - 1

    def forward(self, x, profile=False, visualize=False, embed=None):
        # Fallback for standard 3-ch (or fusion off)
        if (not self.fusion) or x.shape[1] != 6:
            return super().forward(x, profile, visualize, embed)

        L = len(self.model)
        y_img, y_bg = [None] * L, [None] * L
        
        # Split 6-channel input: [B, 6, H, W] -> [B, 3, H, W]
        x_img, x_bg = x[:, :3].contiguous(), x[:, 3:].contiguous()

        # Preprocessing BG (simulating your logic)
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

# ==============================================================================
# 2. MAIN BENCHMARK LOGIC
# ==============================================================================
@torch.no_grad()
def main():
    parser = argparse.ArgumentParser("YOLO Latency Benchmark (Forward + NMS)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt file")
    parser.add_argument("--model_type", type=str, default="yolo11", help="e.g. yolo11, yolov8")
    parser.add_argument("--scale", type=str, default="n", help="n, s, m, l, x")
    parser.add_argument("--mode", type=str, default="no_Fusion", choices=["Fusion", "no_Fusion"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_runs", type=int, default=100)
    parser.add_argument("--half", action="store_true", help="Use FP16 half-precision")
    parser.add_argument("--conf_thresh", type=float, default=0.25, help="NMS confidence threshold")
    parser.add_argument("--iou_thresh", type=float, default=0.45, help="NMS IoU threshold")
    args = parser.parse_args()

    # 1. Setup Device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"🚀 Benchmarking YOLO on: {device}")
    
    # 2. Load Model
    # We must patch the class so torch.load finds it if saved with pickle
    sys.modules['__main__'].MidFusionDetectionModel = MidFusionDetectionModel

    if args.mode == 'Fusion':
        print("🛠️  Loading Custom MidFusion Model...")
        model_yaml = f"{args.model_type}{args.scale}.yaml"
        
        # Load checkpoint manually to handle architecture
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        
        # Extract weights
        if 'model' in ckpt:
            ckpt_model = ckpt['model']
            state_dict = ckpt_model.state_dict() if hasattr(ckpt_model, 'state_dict') else ckpt_model
            names = ckpt_model.names if hasattr(ckpt_model, 'names') else {0: 'object'}
            nc = len(names)
        else:
            state_dict = ckpt
            # Instantiate dummy to get nc
            dummy = YOLO(model_yaml) 
            names = dummy.model.names
            nc = dummy.model.nc

        # Initialize Model
        model = MidFusionDetectionModel(cfg=model_yaml, ch=3, nc=nc, verbose=False, fusion=True).to(device)
        try:
            model.load_state_dict(state_dict)
        except:
            print("⚠️ Strict load failed, trying loose load...")
            model.load_state_dict(state_dict, strict=False)
    else:
        print(f"🛠️  Loading Standard YOLO: {args.checkpoint}")
        yolo_wrapper = YOLO(args.checkpoint)
        model = yolo_wrapper.model.to(device)

    # 3. Model Optimization
    model.eval()
    if args.half and device.type != 'cpu':
        model.half()  # Convert to FP16
        print("✅ Using FP16 (Half Precision)")
    else:
        print("✅ Using FP32 (Full Precision)")

    # 4. Prepare Dummy Input
    # Fusion needs 6 channels (3 RGB + 3 Background), Standard needs 3
    channels = 6 if args.mode == 'Fusion' else 3
    print(f"📦 Input Shape: ({args.batch_size}, {channels}, {args.imgsz}, {args.imgsz})")
    
    dummy_input = torch.randn(args.batch_size, channels, args.imgsz, args.imgsz).to(device)
    if args.half and device.type != 'cpu':
        dummy_input = dummy_input.half()

    # 5. Warmup
    print("🔥 Warming up (50 runs)...")
    for _ in range(50):
        preds = model(dummy_input)
        # We also warmup NMS
        non_max_suppression(preds, conf_thres=args.conf_thresh, iou_thres=args.iou_thresh)
    torch.cuda.synchronize()

    # 6. Benchmark Loop
    print(f"⏱️  Starting Benchmark ({args.num_runs} runs)...")
    timings = []

    for _ in range(args.num_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        # --- A. Forward Pass ---
        preds = model(dummy_input)
        
        # --- B. Post-Process (NMS) ---
        # This is the standard Ultralytics NMS function
        _ = non_max_suppression(preds, 
                                conf_thres=args.conf_thresh, 
                                iou_thres=args.iou_thresh,
                                max_det=300)

        torch.cuda.synchronize()
        end = time.perf_counter()
        timings.append((end - start) * 1000) # ms

    # 7. Results
    timings = np.array(timings)
    avg_ms = np.mean(timings)
    std_ms = np.std(timings)
    fps = (1000 / avg_ms) * args.batch_size

    print("\n" + "="*50)
    print(f"RESULTS: YOLO ({args.mode}) @ {args.imgsz}p")
    print(f"Pipeline: Forward + NMS")
    print("="*50)
    print(f"Average Latency : {avg_ms:.4f} ms ± {std_ms:.4f} ms")
    print(f"Throughput      : {fps:.2f} FPS")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()