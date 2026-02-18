import os
import glob
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tqdm import tqdm
from collections import defaultdict

# --- CONFIGURATION ---
# We look for this string. It covers "mid_val/metrics/map50-95(B)" and "metrics/mAP50-95(B)"
METRIC_FILTER = "map50-95(B)"

EXPECTED_SCENES = [
    '001', '003', '005', '006', '007', '008', '009', '011', '012', '013', '014', '015', 
    '016', '017', '019', '020', '023', '025', '027', '034', '036', '039', '040', '043', 
    '044', '046', '048', '049', '050', '051', '053', '054', '055', '056', '058', '059', 
    '060', '066', '067', '068', '069', '070', '071', '073', '074', '075', '076', '077', 
    '080', '085', '086', '087', '088', '090', '091', '092', '093', '094', '095', '098', 
    '099', '105', '108', '110', '112', '114', '115', '116', '117', '118', '125', '127', 
    '128', '129', '130', '131', '132', '135', '136', '141', '146', '148', '149', '150', 
    '152', '154', '156', '158', '159', '160', '161', '164', '167', '169', '170', '171', 
    '172', '175', '178', '179'
]

FOLDERS_TO_SCAN = [
    "/n/analyticsdata/thesis/Jacob_Justad/Yolo_SAHI_TRACK_v3_runs_clean", 
    "/n/analyticsdata/thesis/Jacob_Justad/Yolo_Baseline_v3_runs_clean",
    "/n/analyticsdata/thesis/Jacob_Justad/Yolo_Ensembly_clean",
    "/n/analyticsdata/thesis/Jacob_Justad/Yolo_SAM3_v3_runs_clean"
]

OUTPUT_FILE = "yolo_final_consolidated.csv"
MISSING_FILE = "yolo_missing_report.csv"

def get_best_file_in_folder(file_list):
    """
    Scans files in a folder. 
    Returns the file path that has the metric and the highest step count.
    """
    best_file = None
    best_step = -1
    best_ea = None
    
    for f in file_list:
        try:
            ea = EventAccumulator(f, size_guidance={'scalars': 0})
            ea.Reload()
            tags = ea.Tags()['scalars']
            
            # Find the specific metric
            matches = [t for t in tags if METRIC_FILTER.lower() in t.lower()]
            
            if matches:
                # Found valid data!
                events = ea.Scalars(matches[0])
                if len(events) > 0:
                    max_step = events[-1].step
                    
                    if max_step > best_step:
                        best_step = max_step
                        best_file = f
                        best_ea = ea
        except Exception:
            continue
            
    return best_file, best_ea

def extract_scene_and_strategy(folder_name):
    # 1. Ignore Winter
    if "winter" in folder_name.lower():
        return None, None
        
    for scene in EXPECTED_SCENES:
        if f"_{scene}_" in folder_name:
            strategy = folder_name.replace(f"_{scene}_", "_XXX_")
            return scene, strategy
    return None, None

def main():
    folder_map = defaultdict(list)
    
    print(f"🔍 Scanning folders for metric containing: '{METRIC_FILTER}'")
    print("   (Ignoring 'winter' folders)")

    # 1. GROUP FILES BY RUN FOLDER
    for root_dir in FOLDERS_TO_SCAN:
        files = glob.glob(os.path.join(root_dir, "**", "*tfevents*"), recursive=True)
        for f in files:
            parent = os.path.dirname(f)
            folder_map[parent].append(f)

    # 2. PROCESS AND CONSOLIDATE
    all_records = []
    
    # We will track what we found to calculate what is missing later
    # Structure: found_registry[Source][Strategy] = Set(Scenes)
    found_registry = defaultdict(lambda: defaultdict(set))
    
    print(f"   Processing {len(folder_map)} folders...")
    
    for folder, files in tqdm(folder_map.items()):
        folder_name = os.path.basename(folder)
        
        # Parse Info
        scene, strategy_template = extract_scene_and_strategy(folder_name)
        
        # Determine Source (e.g. Yolo_Baseline...)
        source = "Unknown"
        for r in FOLDERS_TO_SCAN:
            if folder.startswith(r):
                source = os.path.basename(os.path.normpath(r))
                break
        
        # Skip if it's winter or unknown scene
        if not scene or not strategy_template:
            continue

        # FIND BEST FILE WITH DATA
        best_file, best_ea = get_best_file_in_folder(files)
        
        if best_ea:
            # SUCCESS: We have data for this Scene+Strategy
            found_registry[source][strategy_template].add(scene)
            
            # Extract Data
            tags = best_ea.Tags()['scalars']
            relevant_tags = [t for t in tags if METRIC_FILTER.lower() in t.lower()]
            
            for tag in relevant_tags:
                events = best_ea.Scalars(tag)
                for e in events:
                    all_records.append({
                        "Source": source,
                        "Scene": scene,
                        "Strategy": strategy_template.replace("_XXX_", "_{SCENE}_"), 
                        "Tag": tag,
                        "Step": e.step,
                        "Value": e.value
                    })

    # 3. SAVE CONSOLIDATED DATA
    if all_records:
        df = pd.DataFrame(all_records)
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"\n💾 Saved {len(df)} rows to {OUTPUT_FILE}")
    else:
        print("\n❌ No valid data found containing that metric.")

    # 4. GENERATE MISSING REPORT
    print("\n" + "="*40)
    print("📊 MISSING SCENES REPORT")
    
    missing_records = []
    
    for source, strategies in found_registry.items():
        for strategy, found_scenes in strategies.items():
            
            # Check against expected list
            missing = [s for s in EXPECTED_SCENES if s not in found_scenes]
            
            readable_strategy = strategy.replace("_XXX_", "_{SCENE}_")
            
            if missing:
                for m in missing:
                    missing_records.append({
                        "Source": source,
                        "Strategy": readable_strategy,
                        "Missing_Scene": m,
                        "Reason": "Empty File / Missing Metric"
                    })
    
    if missing_records:
        df_missing = pd.DataFrame(missing_records)
        df_missing.to_csv(MISSING_FILE, index=False)
        print(f"❌ FOUND {len(missing_records)} MISSING SCENES")
        print(f"📄 Details saved to: {MISSING_FILE}")
        print("\nPreview of missing:")
        print(df_missing.head(10).to_string(index=False))
    else:
        print("🎉 COMPLETE! Every strategy found has all 100 scenes with valid data.")
        
    print("="*40)

if __name__ == "__main__":
    main()