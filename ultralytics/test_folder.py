import os
import glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- CONFIGURATION ---
# The root folder where you think this file lives
ROOT_DIR = "/n/analyticsdata/thesis/Jacob_Justad/Yolo_SAHI_TRACK_v3_runs_clean"

# The specific folder name you verified exists
TARGET_FOLDER_NAME = "yolo11l_006_Fusion_imgsz640_frz"

# The metric we require
METRIC_FILTER = "map50-95(B)"

def main():
    print(f"🕵️‍♀️ HUNTING FOR: {TARGET_FOLDER_NAME}")
    print(f"    in {ROOT_DIR}\n")
    
    # 1. Find the folder
    found_paths = glob.glob(os.path.join(ROOT_DIR, "**", TARGET_FOLDER_NAME), recursive=True)
    
    if not found_paths:
        print("❌ FOLDER NOT FOUND.")
        print("   Are you sure it is inside the specific ROOT_DIR path above?")
        print("   Check for typos or if it is in a different 'runs' folder.")
        return

    full_folder_path = found_paths[0]
    print(f"✅ Folder Found: {full_folder_path}")
    
    # 2. Look for Event Files
    event_files = glob.glob(os.path.join(full_folder_path, "*tfevents*"))
    
    if not event_files:
        print("❌ FOLDER IS EMPTY. No 'tfevents' file found inside.")
        return
        
    print(f"   Contains {len(event_files)} event file(s).")
    
    # 3. Inspect the File Content
    for f in event_files:
        print(f"\n📄 Inspecting: {os.path.basename(f)}")
        try:
            # Load ALL tags to see what is inside
            ea = EventAccumulator(f, size_guidance={'scalars': 0})
            ea.Reload()
            tags = ea.Tags()['scalars']
            
            if not tags:
                print("   ⚠️  File is valid but HAS NO SCALAR DATA (Empty log).")
                continue
            
            # Check for our metric
            matches = [t for t in tags if METRIC_FILTER.lower() in t.lower()]
            
            if matches:
                print(f"   ✅ SUCCESS! Found metric: '{matches[0]}'")
                events = ea.Scalars(matches[0])
                print(f"      Step Count: {len(events)}")
                print(f"      Last Step:  {events[-1].step}")
                print(f"      Last Value: {events[-1].value}")
            else:
                print(f"   ❌ MISSING METRIC. searched for '{METRIC_FILTER}'")
                print(f"      Available tags: {tags[:5]}...") # Print first 5 tags
                
        except Exception as e:
            print(f"   ☠️  CORRUPTED FILE. Error: {e}")

if __name__ == "__main__":
    main()