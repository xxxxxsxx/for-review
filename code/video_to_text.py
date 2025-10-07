import os
import json
import base64
import time
import requests
import re
from tqdm import tqdm
import openai

# === Configuration ===
API_KEY = ""  # Your OpenAI API Key
API_URL = "https://api.openai.com/v1/chat/completions"
MODEL = "gpt-4o"

# Path configuration
IMAGE_FOLDER = r""              # Path to folder containing video frames
INPUT_JSON_PATH = r""           # Path to input JSON file (containing transcriptions, etc.)
CHINESE_REFERENCE_PATH = r"dataset\sample\douyin_video_sample.json"    # Path to douyin_video_sample.json (for Chinese videos)
ENGLISH_REFERENCE_PATH = r"dataset\sample\youtube_video_sample.json"    # Path to youtube_video_sample.json (for English videos)
OUTPUT_JSON_PATH = r""          # Path to final output JSON file

FRAME_INTERVAL = 3  # Interval for selecting frames

# === Initialize OpenAI client ===
client = openai.OpenAI(api_key=API_KEY)

# === Utility Functions ===
def load_json(path):
    """Load JSON file"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"❌ Failed to load JSON file {path}: {e}")
        return []

def encode_image_to_base64(path):
    """Encode image to base64"""
    try:
        with open(path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception as e:
        print(f"⚠️ Failed to encode image {path}: {e}")
        return None

def get_images_from_folder(folder_path):
    """Get image files from folder"""
    if not os.path.isdir(folder_path):
        return []
    return sorted([
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

def detect_language(texts: list[str]) -> str:
    """Detect text language"""
    combined = " ".join(texts)
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', combined)
    if len(chinese_chars) / max(len(combined), 1) > 0.2:
        return "zh"
    return "en"

def is_chinese(text):
    """Check if text is Chinese"""
    return bool(re.search(r'[\u4e00-\u9fff]', text))

# === Video Description Generation ===
def generate_video_description(transcription, video_intro, frames, lang="en", max_images_per_batch=5, max_retries=3, temperature=0.3):
    """Generate video description"""
    full_description = ""

    system_prompt = (
        "You are a video content narration expert. Your task is to describe the video story based on the key frame images and the audio transcription. "
        "Write a complete story-like video description in English, combining the visual and audio content, so that someone who hasn't seen the video can fully understand what it is about. "
        "Be vivid, coherent, and realistic in describing the characters, actions, scenes, plot, and emotional development in the video."
    )
    
    text_prompt_template = (
        "Below is the video's introduction, audio transcript, and some keyframe images (batch {batch_idx}):\n\n"
        "Video introduction: {video_intro}\n\n"
        "Audio transcript: {transcription}\n\n"
        "The smaller the image filename number, the earlier it appears in the video. Please write a natural, coherent, story-like description of the video content."
    )

    for batch_idx in range(0, len(frames), max_images_per_batch):
        image_batch = frames[batch_idx:batch_idx + max_images_per_batch]
        image_messages = []

        for frame_path in image_batch:
            base64_img = encode_image_to_base64(frame_path)
            if base64_img:
                image_messages.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}
                })

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text_prompt_template.format(
                        batch_idx=batch_idx // max_images_per_batch + 1,
                        video_intro=video_intro,
                        transcription=transcription
                    )},
                    *image_messages
                ]
            }
        ]

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        data = {
            "model": MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 2048
        }

        for attempt in range(1, max_retries + 1):
            try:
                res = requests.post(API_URL, headers=headers, json=data, timeout=180)
                res.raise_for_status()
                content = res.json()["choices"][0]["message"]["content"]
                full_description += content.strip() + "\n"
                print(f"✅ Batch {batch_idx // max_images_per_batch + 1} description generated successfully")
                break
            except Exception as e:
                print(f"⚠️ API call failed (batch {batch_idx // max_images_per_batch + 1}, attempt {attempt}/{max_retries}): {e}")
                if attempt < max_retries:
                    time.sleep(2 * attempt)
                else:
                    print("⏭️ Maximum retries reached, skipping this batch.")

    return full_description.strip()

# === Video Classification ===
def generate_classification_prompt(reference_data, target_item, use_chinese):
    """Generate classification prompt"""
    if use_chinese:
        category_definition = """视频分类包括以下六类，请根据视频简介、转录内容和视频描述进行判断：
1. 搞笑短剧类：有明显剧情、角色扮演、情景演绎的视频；
2. 日常生活段子类：无明显剧情，只是记录生活中的搞笑瞬间；
3. 动物搞笑类：和动物相关的搞笑视频；
4. 幽默解说类：以幽默语言对某一事件、赛事或物品进行解说的视频；
5. 脱口秀表演相声表演类：以幽默的方式进行语言表演，通常包含相声、脱口秀等形式的视频；
6. 其他：不符合以上分类的视频。
"""
        
        examples = ""
        for item in reference_data[:5]:
            examples += f"""视频简介：{item["video_introduction"]}
转录内容：{item["all_transcription"]}
类别：{item["label"]}\n\n"""
        
        prompt = f"""{category_definition}

以下是一些已标注的视频示例：
{examples}
请根据上述分类定义和示例，为下面这个视频判断其类别，并说明原因：

视频简介：{target_item["video_introduction"]}
转录内容：{target_item["all_transcription"]}
视频描述：{target_item["video_description"]}
"""
    else:
        category_definition = """There are six categories for video classification:
1. Comedy Skit: Videos with a clear storyline, role-playing, or situational performances.
2. Funny Everyday Moments: Videos without a clear plot, simply capturing humorous moments from daily life.
3. Animal Comedy: Funny videos involving animals.
4. Humorous Commentary: Videos where someone humorously explains or narrates an event, competition, or object.
5. Talk Show / Crosstalk Performance: Videos featuring humorous verbal performances, usually in the form of stand-up comedy or traditional Chinese crosstalk.
6. Other: Videos that don't fit the above categories.
"""
        
        examples = ""
        for item in reference_data[:5]:
            examples += f"""Video Introduction: {item["video_introduction"]}
Transcription: {item["all_transcription"]}
Category: {item["label"]}\n\n"""
        
        prompt = f"""{category_definition}

Here are some labeled examples:
{examples}
Based on the above definitions and samples, please classify the following video and explain your reasoning:

Video Introduction: {target_item["video_introduction"]}
Transcription: {target_item["all_transcription"]}
Video Description: {target_item["video_description"]}
"""
    return prompt

def classify_video(target_item, reference_data):
    """Classify video"""
    # Determine language based on video description
    use_chinese = is_chinese(target_item["video_description"])
    prompt = generate_classification_prompt(reference_data, target_item, use_chinese)

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        content = response.choices[0].message.content

        # Match classification labels based on language
        if use_chinese:
            labels = ["搞笑短剧类", "日常生活段子类", "动物搞笑类", "幽默解说类", "脱口秀表演相声表演类", "其他"]
        else:
            labels = ["Comedy Skit", "Funny Everyday Moments", "Animal Comedy", "Humorous Commentary", "Talk Show / Crosstalk Performance", "Other"]

        matched = False
        for label in labels:
            if label in content:
                target_item["label"] = label
                matched = True
                break

        if not matched:
            if use_chinese:
                target_item["label"] = "无匹配分类"
            else:
                target_item["label"] = "No matching category"

        target_item["classification_reason"] = content
        return target_item
    
    except Exception as e:
        print(f"⚠️ Classification failed: {e}")
        use_chinese = is_chinese(target_item["video_description"])
        if use_chinese:
            target_item["label"] = "分类失败"
            target_item["classification_reason"] = f"API调用出错: {str(e)}"
        else:
            target_item["label"] = "Classification failed"
            target_item["classification_reason"] = f"API call error: {str(e)}"
        return target_item

# === Main Processing Pipeline ===
def process_videos():
    """Complete video processing pipeline: description generation + classification"""
    print("🚀 Starting video processing pipeline...")
    
    # Load input data and reference data
    print("📂 Loading data files...")
    input_data = load_json(INPUT_JSON_PATH)
    chinese_reference_data = load_json(CHINESE_REFERENCE_PATH)
    english_reference_data = load_json(ENGLISH_REFERENCE_PATH)
    
    if not input_data:
        print("❌ Input data is empty, exiting program")
        return
    
    if not chinese_reference_data:
        print("⚠️ Chinese reference data (douyin_video_sample.json) is empty")
    
    if not english_reference_data:
        print("⚠️ English reference data (youtube_video_sample.json) is empty")
    
    output_data = []

    # Step 1: Generate video descriptions
    print("\n🎬 Starting video description generation...")
    for video in tqdm(input_data, desc="Generating descriptions"):
        video_id = str(video.get("id", "")).strip()
        video_file = f"{video_id}.mp4"
        transcription = video.get("all_transcription", "")
        video_intro = video.get("video_introduction", "No introduction provided.")

        # Detect language
        lang = detect_language([transcription, video_intro])

        # Get frame images
        base_path = os.path.join(IMAGE_FOLDER, video_id)
        frames_dir = os.path.join(base_path, "frames") if os.path.isdir(os.path.join(base_path, "frames")) else base_path
        all_frames = get_images_from_folder(frames_dir)
        frames = all_frames[::FRAME_INTERVAL]

        if not frames:
            print(f"⚠️ No valid frames for video {video_id}, skipping. (Path: {frames_dir})")
            # Keep original data even if no frames are found
            video_data = {
                "id": video_id,
                "video_url": video_file,
                "video_introduction": video_intro,
                "label": video.get("label", ""),
                "all_transcription": transcription,
                "video_description": "Unable to generate description: no video frames found",
                "classification_reason": ""
            }
            output_data.append(video_data)
            continue

        # Generate video description
        print(f"🎯 Processing video {video_id}...")
        description = generate_video_description(transcription, video_intro, frames, lang=lang)

        # Build video data
        video_data = {
            "id": video_id,
            "video_url": video_file,
            "video_introduction": video_intro,
            "label": video.get("label", ""),  # Keep original label if exists
            "all_transcription": transcription,
            "video_description": description,
            "classification_reason": ""
        }
        
        output_data.append(video_data)

    # Step 2: Classify videos with generated descriptions
    print("\n🏷️ Starting video classification...")
    for i, video_data in enumerate(tqdm(output_data, desc="Classifying videos")):
        if video_data["video_description"] and not video_data["video_description"].startswith("Unable to generate description"):
            print(f"🔍 Classifying video {video_data['id']}...")
            
            # Determine which reference data to use based on video description language
            description_is_chinese = is_chinese(video_data["video_description"])
            if description_is_chinese:
                reference_data = chinese_reference_data
                print(f"  Using Chinese reference data (douyin_video_sample.json)")
            else:
                reference_data = english_reference_data
                print(f"  Using English reference data (youtube_video_sample.json)")
            
            classified_video = classify_video(video_data, reference_data)
            output_data[i] = classified_video
        else:
            print(f"⏭️ Skipping classification for video {video_data['id']} (no valid description)")
            output_data[i]["label"] = "Unable to classify"
            output_data[i]["classification_reason"] = "No valid video description"

    # Save final results
    print(f"\n💾 Saving results to {OUTPUT_JSON_PATH}...")
    os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Processing complete! Processed {len(output_data)} videos")
    print(f"📄 Results saved to: {OUTPUT_JSON_PATH}")
    
    # Classification statistics
    classification_stats = {}
    chinese_count = 0
    english_count = 0
    
    for video in output_data:
        label = video.get("label", "Unknown")
        classification_stats[label] = classification_stats.get(label, 0) + 1
        
        # Count language distribution
        if video["video_description"] and not video["video_description"].startswith("Unable to generate description"):
            if is_chinese(video["video_description"]):
                chinese_count += 1
            else:
                english_count += 1
    
    print("\n📊 Classification Statistics:")
    for label, count in classification_stats.items():
        print(f"  {label}: {count}")
    
    print(f"\n🌐 Language Distribution:")
    print(f"  Chinese descriptions: {chinese_count}")
    print(f"  English descriptions: {english_count}")
    print(f"  Total valid descriptions: {chinese_count + english_count}")

# === Program Entry Point ===
if __name__ == "__main__":
    print("🎥 Video Description Generation and Classification Tool")
    print("=" * 60)
    
    # Check necessary configurations
    if not API_KEY:
        print("❌ Please set API_KEY")
        exit(1)
    
    if not all([IMAGE_FOLDER, INPUT_JSON_PATH, CHINESE_REFERENCE_PATH, ENGLISH_REFERENCE_PATH, OUTPUT_JSON_PATH]):
        print("❌ Please set all necessary path configurations")
        print("   Required paths:")
        print("   - IMAGE_FOLDER: Path to video frames")
        print("   - INPUT_JSON_PATH: Input data file")
        print("   - CHINESE_REFERENCE_PATH: douyin_video_sample.json")
        print("   - ENGLISH_REFERENCE_PATH: youtube_video_sample.json")
        print("   - OUTPUT_JSON_PATH: Output file path")
        exit(1)
    
    process_videos()