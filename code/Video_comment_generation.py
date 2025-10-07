import os, json, random, requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import jieba
from langdetect import detect

# ---------- Config ----------
config = {
    "input_video_file": "data/input_videos.json",
    "comment_label_file": "data/comment_labels.json",
    "output_comment_file": "results/generated_comments.json",
    "comment_sample_folder": "samples/comment_styles/",
    "video_sample_folder": "samples/video_samples/",
    "hot_meme_folder": "resources/hot_memes/",
    "chat_model": "gpt-4o",  # OpenAI or Azure API client required
    "save_hot_meme": True,
    "valid_comment_types": ["Plain Humor", "Meme Application", "Narrative Echo", "Emotional Resonance"],
    "max_workers": 8
}
import openai

client = openai
client.api_key = "your-openai-api-key"  # Set your OpenAI API key here


# ---------- Basic Utilities ----------
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def extract_keywords(text):
    return set(jieba.cut_for_search(text))

def is_chinese(text):
    try:
        return detect(text) in ["zh-cn", "zh"]
    except:
        return False

# ---------- Meme Extraction Module ----------
def search_meme_explanation(keyword):
    headers = {"User-Agent": "Mozilla/5.0"}

    # 中文关键词 → 热梗百科
    if is_chinese(keyword):
        cn_url = f"https://regengbaike.com/search?q={keyword}"
        try:
            r = requests.get(cn_url, headers=headers, timeout=5)
            soup = BeautifulSoup(r.text, 'html.parser')
            result = soup.find("div", class_="search-result")
            if result:
                title = result.find("h2").text.strip()
                desc = result.find("p").text.strip()
                return title, desc
        except:
            pass
        return "", ""

    # 英文关键词 → Urban Dictionary
    urban_url = f"https://www.urbandictionary.com/define.php?term={keyword}"
    try:
        res = requests.get(urban_url, headers=headers, timeout=5)
        soup = BeautifulSoup(res.text, "html.parser")
        word = soup.find("a", class_="word")
        meaning = soup.find("div", class_="meaning")
        if word and meaning:
            return word.text.strip(), meaning.text.strip()
    except:
        pass

    # 英文关键词 → Know Your Meme
    know_url = f"https://knowyourmeme.com/search?q={keyword}"
    try:
        res = requests.get(know_url, headers=headers, timeout=5)
        soup = BeautifulSoup(res.text, "html.parser")
        entry = soup.find("td", class_="entry-info")
        if entry:
            link = "https://knowyourmeme.com" + entry.find("a")["href"]
            detail = requests.get(link, headers=headers, timeout=5)
            detail_soup = BeautifulSoup(detail.text, "html.parser")
            about = detail_soup.find("section", id="about")
            if about:
                title = entry.find("a").text.strip()
                desc = about.text.strip().split("\n")[0]
                return title, desc
    except:
        pass

    # 英文关键词 → Meme Generator（备用）
    meme_gen_url = f"https://memegenerator.net/search/{keyword}"
    try:
        res = requests.get(meme_gen_url, headers=headers, timeout=5)
        soup = BeautifulSoup(res.text, "html.parser")
        result = soup.find("a", class_="item-title")
        if result:
            title = result.text.strip()
            return title, f"Related meme found: {title}"
    except:
        pass

    return "", ""



def load_cached_meme(keyword):
    folder = config["hot_meme_folder"]
    if not os.path.exists(folder): return None
    for fname in os.listdir(folder):
        if fname.endswith(".json"):
            meme = load_json(os.path.join(folder, fname))
            if keyword in meme.get("meme_name", "") or keyword in meme.get("definition", ""):
                return meme
    return None

def save_or_update_meme(meme_data, context=None, example=None):
    folder = config["hot_meme_folder"]
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{meme_data['meme_name']}.json")
    existing = load_json(path) if os.path.exists(path) else meme_data
    if context and context not in existing["contexts"]:
        existing["contexts"].append(context)
    if example and example not in existing["examples"]:
        existing["examples"].append(example)
    save_json(existing, path)

def find_related_meme(video_info):
    content = f"{video_info.get('video_introduction','')} {video_info.get('video_description','')} {video_info.get('all_transcription','')}"
    keywords = extract_keywords(content)
    for word in keywords:
        cached = load_cached_meme(word)
        if cached: return cached
        title, desc = search_meme_explanation(word)
        if title and desc:
            meme = {
                "meme_name": title,
                "definition": desc,
                "contexts": [video_info.get("video_description","")],
                "examples": []
            }
            if config["save_hot_meme"]:
                save_or_update_meme(meme, video_info.get("video_description", ""), "")
            return meme
    return None

# ---------- Comment Generation ----------
def get_sample_comments_by_type(comment_type):
    path = os.path.join(config["comment_sample_folder"], f"{comment_type}.json")
    return load_json(path) if os.path.exists(path) else []

def build_prompt(video_info, comment_type, comment_samples, meme_data=None):
    description = video_info.get("video_description", "")
    is_cn = is_chinese(description)

    if is_cn:
        prompt = f"""
你是一个视频评论生成器，请参考下方评论的风格，生成一句风格一致的原创评论。

评论类型：{comment_type}
视频介绍：{video_info.get("video_introduction", "")}
视频描述：{description}
"""
        if comment_type == "梗应用" and meme_data:
            prompt += f"\n请使用梗“{meme_data['meme_name']}”，其定义是：“{meme_data['definition']}”。"
        prompt += "\n示例评论：\n"
    else:
        prompt = f"""
You are a short video comment generator. Please write one new original comment that matches the tone and style of the samples below.

Comment Type: {comment_type}
Video Introduction: {video_info.get("video_introduction", "")}
Video Description: {description}
"""
        if comment_type == "Meme Application" and meme_data:
            prompt += f"\nIncorporate the meme '{meme_data['meme_name']}', which is defined as: “{meme_data['definition']}”."
        prompt += "\nExample Comments:\n"

    for idx, comment in enumerate(comment_samples[:5], 1):
        prompt += f"{idx}. {comment}\n"

    prompt += "\nGenerate one new comment:"
    return prompt.strip()

def generate_comment(prompt):
    response = client.chat.completions.create(
        model=config["chat_model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=0.95
    )
    return response.choices[0].message.content.strip()

# ---------- Per-Video Processing ----------
def process_single_video(video, label_lookup):
    label = video.get("label", "")
    folder = config["video_sample_folder"]
    label_path = os.path.join(folder, f"{label}.json") if label else None

    if label_path and os.path.exists(label_path):
        samples = load_json(label_path)
    else:
        all_samples = []
        for fname in os.listdir(folder):
            if fname.endswith(".json"):
                all_samples.extend(load_json(os.path.join(folder, fname)))
        samples = random.sample(all_samples, min(10, len(all_samples)))

    matched_id = samples[0].get("id", "")
    comment_type = label_lookup.get(matched_id, "Plain Humor")

    if comment_type not in config["valid_comment_types"]:
        alternative_types = [t for t in config["valid_comment_types"] if t != "Plain Humor"]
        comment_type = random.choice(alternative_types) if alternative_types else "Plain Humor"

    meme_data = find_related_meme(video) if comment_type == "Meme Application" else None
    comment_samples = get_sample_comments_by_type(comment_type)
    prompt = build_prompt(video, comment_type, comment_samples, meme_data)
    comment = generate_comment(prompt)

    video["generated_comment"] = comment
    video["comment_type"] = comment_type
    if config["save_hot_meme"] and meme_data:
        save_or_update_meme(meme_data, video.get("video_description",""), comment)

    return video

# ---------- Main Pipeline ----------
def process_videos():
    videos = load_json(config["input_video_file"])
    label_data = load_json(config["comment_label_file"])
    label_lookup = {item["id"]: item["C1_label"] for item in label_data}

    results = []
    with ThreadPoolExecutor(max_workers=config["max_workers"]) as executor:
        futures = [executor.submit(process_single_video, video, label_lookup) for video in videos]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating comments concurrently"):
            try:
                results.append(future.result())
            except Exception as e:
                print(f"⚠️ Error processing video: {e}")

    save_json(results, config["output_comment_file"])
    print(f"✅ Comments saved to: {config['output_comment_file']}")

# ---------- Execute ----------
if __name__ == "__main__":
    process_videos()
