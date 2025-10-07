import os
import json
import re

def sanitize_filename(name):
    """Ensure the filename is valid for the filesystem"""
    return re.sub(r'[<>:"/\\|?*]', '_', name)

def split_json_by_label(input_path, output_dir):
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Load JSON data
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Group items by their label
    label_dict = {}
    for item in data:
        label = item.get("label", "undefined")
        label_dict.setdefault(label, []).append(item)

    # Save each label group to a separate JSON file
    for label, items in label_dict.items():
        filename = sanitize_filename(label) + ".json"
        file_path = os.path.join(output_dir, filename)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False, indent=2)

    print(f"Splitting completed. {len(label_dict)} files generated.")

# Example usage (set dynamically or use argument injection)
input_json_path = ""       # Path to input JSON file
output_directory = ""      # Path to folder where output files will be saved
split_json_by_label(input_json_path, output_directory)
