import json
import os
import numpy as np
import jieba
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from collections import defaultdict, Counter
from transformers import pipeline

# Load semantic similarity model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load sentiment analysis model
# sentiment_model = pipeline("sentiment-analysis", model="roberta-base-finetuned-dianping-chinese")
sentiment_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")


def get_sentiment_label(text):
    result = sentiment_model(text[:512])[0]['label']
    return result  # 'POSITIVE', 'NEGATIVE', 'NEUTRAL'

# Paths
sample_files = [
    r'dataset\sample\douyin_comments_sample.json',
    r'evaluation\original_comments_for_douyin.json'
]
reference_file = r'evaluation\original_comments_for_douyin.json'
agent_files = [
    r'result\douyin\douyin_comments_GPT-4o.json',
    r'result\douyin\douyin_comments_livechat.json',
    r'result\douyin\douyin_comments_LOLgorithm.json',
    r'result\douyin\douyin_comments_V2Xum-LLM.json'
]

# Load sample comments for originality scoring
sample_comment_vecs = []
video_comments_map = defaultdict(list)
for file in sample_files:
    with open(file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for item in data:
            video_id = item.get('id', f"vid_{len(video_comments_map)}")
            for i in range(1, 6):
                comment = item.get(f'comment_{i}', '').strip()
                if comment:
                    sample_comment_vecs.append(comment)
                    video_comments_map[video_id].append(comment)
sample_comment_vecs = model.encode(sample_comment_vecs) if sample_comment_vecs else np.array([])
print(f"✅ Loaded {len(sample_comment_vecs)} sample comments for originality scoring")

# Load reference specificity scores
reference_specificities = {}
with open(reference_file, 'r', encoding='utf-8') as f:
    ref_data = json.load(f)
    for item in ref_data:
        video_desc = item.get('video_description', '').strip()
        video_id = item.get('id', f"vid_{len(reference_specificities)}")
        sims = []
        for i in range(1, 6):
            comment = item.get(f'comment_{i}', '').strip()
            if comment and video_desc:
                comment_vec = model.encode([comment])
                desc_vec = model.encode([video_desc])
                sim = cosine_similarity(comment_vec, desc_vec).item()
                sims.append(sim)
        if sims:
            reference_specificities[video_id] = np.mean(sims)
print(f"✅ Loaded reference specificity scores for {len(reference_specificities)} videos")

# Scoring function
def score_comment(comment, video_description, all_comments, video_id):
    scores = {}
    comment_vec = model.encode([comment])

    # 原创性
    sim_to_samples = cosine_similarity(comment_vec, sample_comment_vecs).max() if sample_comment_vecs.size > 0 else 0
    is_summary_like = any(kw in comment for kw in ['视频', '画面', '场景', '描述', '故事'])
    is_repetitive = all_comments.count(comment) > 1
    originality = 10 - sim_to_samples * 10
    if is_summary_like:
        originality -= 3
    if is_repetitive:
        originality -= 3
    scores['原创性'] = max(0, round(originality, 2))

    # 具体性
    if video_description.strip() and video_id in reference_specificities:
        desc_vec = model.encode([video_description])
        current_similarity = cosine_similarity(comment_vec, desc_vec).item()
        ref_similarity = reference_specificities[video_id]
        diff = abs(current_similarity - ref_similarity)
        specificity = max(0, 10 - diff * 10)
    else:
        specificity = 0
    scores['具体性'] = round(specificity, 2)

    # 风格符合性（新版）
    ideal_length = 30
    length_penalty = abs(len(comment) - ideal_length) / ideal_length
    length_deduction = min(length_penalty * 5, 5)

    try:
        comment_sentiment = get_sentiment_label(comment)
        description_sentiment = get_sentiment_label(video_description)
        sentiment_score = 10 if comment_sentiment == description_sentiment else 5
    except:
        sentiment_score = 5  # fallback

    comment_similarities = cosine_similarity(comment_vec, model.encode(all_comments))
    max_sim_to_others = sorted(comment_similarities[0], reverse=True)[1]
    is_semantically_repetitive = max_sim_to_others > 0.75
    if is_repetitive or is_semantically_repetitive:
        sentiment_score = min(sentiment_score, 1)

    style_score = sentiment_score - length_deduction
    scores['风格符合性'] = round(max(0, min(10, style_score)), 2)

    return scores

# Aggregate scores
results = defaultdict(lambda: {'原创性': [], '具体性': [], '风格符合性': []})

for file in agent_files:
    with open(file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        all_comments = [item['comment'] for item in data if 'comment' in item]
        for item in data:
            comment = item.get('comment', '').strip()
            video_desc = item.get('video_description', '').strip()
            video_id = item.get('video_id', '')
            if comment and video_desc and video_id:
                scores = score_comment(comment, video_desc, all_comments, video_id)
                for k in scores:
                    results[file][k].append(scores[k])

# Print final scores
print("\n📊 Agent 评论评分汇总（满分 10）")
for agent, score_dict in results.items():
    print(f"\nAgent: {os.path.basename(agent)}")
    averages = {k: np.mean(v) for k, v in score_dict.items()}
    for k, avg in averages.items():
        print(f" {k}: {round(avg, 2)}")
    total_avg = np.mean(list(averages.values()))
    print(f" 总分: {round(total_avg, 2)}")
