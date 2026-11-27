import os
import json
import pandas as pd

def generate_metadata(data_type="color"):
    """
    Extracts metadata from local PlantVillage dataset and exports to CSV.
    data_type: 'color', 'grayscale', or 'segmented'
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data", "01_raw")
    leaf_map_path = os.path.join(base_dir, "data", "01_raw", "PlantVillage", "leaf_grouping", "leaf-map.json")
    
    # Load leaf map
    leaf_map = {}
    if os.path.exists(leaf_map_path):
        with open(leaf_map_path, "r") as f:
            leaf_map = json.load(f)
    else:
        print(f"Warning: leaf-map.json not found at {leaf_map_path}")
            
    records = []
    
    # Process both train and test splits
    for split in ["train", "test"]:
        split_file_path = os.path.join(base_dir, "data", "01_raw", "PlantVillage", "splits", f"{data_type}_{split}.txt")
        
        if not os.path.exists(split_file_path):
            print(f"Warning: {split_file_path} not found. Skipping.")
            continue
            
        with open(split_file_path, "r") as f:
            file_list = [line.strip() for line in f if line.strip()]
            
        for file_rel_path in file_list:
            # We construct absolute path to ensure we can check it if needed,
            # but we'll store both absolute and relative in the CSV.
            file_path = os.path.join(data_dir, file_rel_path)
            
            parts = file_rel_path.split("/")
            if len(parts) < 4:
                continue
                
            # Expected format: raw/<data_type>/<class_name>/<file_name>
            class_name = parts[2]
            file_name = parts[3]
            
            # Extract crop and disease
            sub_parts = class_name.split("___")
            crop = sub_parts[0]
            disease = sub_parts[1] if len(sub_parts) > 1 else "unknown"
            
            # Logic to determine leaf_id
            image_identifier = file_name.replace("_final_masked", "")
            if "___" in image_identifier:
                image_identifier = image_identifier.split("___")[-1]
            
            image_identifier = image_identifier.split("copy")[0]
            image_identifier = image_identifier.replace(".jpg", "").replace(".JPG", "").replace(".png", "").replace(".PNG", "")
            image_identifier = image_identifier.strip()
            
            leaf_id = "unknown"
            lookup_key = image_identifier.lower().strip()
            
            if lookup_key in leaf_map:
                suggestions = leaf_map[lookup_key]
                if len(suggestions) == 1:
                    leaf_id = suggestions[0]
                else:
                    found = False
                    for suggestion in suggestions:
                        if class_name in suggestion:
                            leaf_id = suggestion
                            found = True
                            break
                    if not found:
                        leaf_id = f"fallback_{image_identifier}" 
            else:
                leaf_id = f"fallback_{image_identifier}"
                
            records.append({
                "absolute_path": file_path,
                "relative_path": file_rel_path,
                "label": class_name,
                "crop": crop,
                "disease": disease,
                "leaf_id": leaf_id,
                "split": split
            })
            
    if records:
        df = pd.DataFrame(records)
        output_csv = os.path.join("data/02_fused", f"plant_village_{data_type}_metadata.csv")
        
        df.to_csv(output_csv, index=False)
        print(f"Successfully generated metadata with {len(df)} records at:\n{output_csv}")
    else:
        print("No records found to process.")

if __name__ == "__main__":
    print("Generating metadata for 'color' images...")
    generate_metadata(data_type="color")
