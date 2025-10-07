import json
import os
from collections import defaultdict

# ==== 📂 Load JSON ====

def load_json(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)

# ==== 💾 Save grouped comments to folder ====

def save_grouped_comments(grouped_comments, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for label, comments in grouped_comments.items():
        filename = os.path.join(output_folder, f"{label}.json")
        formatted_comments = [{"Comment": comment["comment"]} for comment in comments]
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(formatted_comments, f, ensure_ascii=False, indent=2)

# ==== 🧠 Group comments by label ====

def group_comments_by_label(data):
    grouped_comments = defaultdict(list)

    for video in data:
        for i in range(1, 6):  # Supports up to comment_5 / C5_label
            comment_key = f"comment_{i}"
            label_key = f"C{i}_label"
            if comment_key in video and label_key in video:
                comment = video[comment_key]
                label = video[label_key]
                grouped_comments[label].append({
                    "id": video["id"],
                    "video_url": video["video_url"],
                    "video_introduction": video["video_introduction"],
                    "comment": comment,
                    "label": label
                })

    return grouped_comments

# ==== 🚀 Main Process ====

def main():
    # Set dynamically or pass in via CLI/config
    input_file = ""        # Path to input JSON file
    output_folder = ""     # Path to output folder

    data = load_json(input_file)
    grouped_comments = group_comments_by_label(data)
    save_grouped_comments(grouped_comments, output_folder)

    print(f"\n✅ Comments grouped by label and saved to: {output_folder}")

# ==== 🏁 Entry Point ====

if __name__ == "__main__":
    main()
