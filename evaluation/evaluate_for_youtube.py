import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

# 初始化模型
model = SentenceTransformer('all-MiniLM-L6-v2')
sentiment_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")


# 文件路径
sample_paths = [
    r'dataset\sample\youtube_comments_sample.json',
    r'evaluation\original_comments_for_youtube.json'
]
agent_paths = [
    r'result\youtube\youtube_comments_LOLgorithm.json',
    r'result\youtube\youtube_comments_GPT-4o.json',
    r'result\youtube\douyin_comments_V2Xum-LLM.json',
    r'result\youtube\youtube_comments_livechat.json'
]

# 加载样本评论和视频描述
def load_comments_and_descriptions(paths):
    comments = []
    descriptions = {}
    for path in paths:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in data:
                video_id = str(item.get('video_id') or item.get('id'))
                comment = item.get('comment') or item.get('comment_1')
                desc = item.get('video_description', '')
                if comment:
                    comments.append(comment)
                if desc:
                    descriptions[video_id] = desc
    return comments, descriptions

sample_comments, sample_descriptions = load_comments_and_descriptions(sample_paths)

# 样本具体性基准
def compute_baseline_specificity(descriptions, comments):
    scores = []
    for video_id, desc in descriptions.items():
        for comment in comments:
            scores.append(cosine_similarity(model.encode([comment]), model.encode([desc]))[0][0])
    return np.mean(scores)

baseline_specificity = compute_baseline_specificity(sample_descriptions, sample_comments)

# 情感标签
def get_sentiment_label(text):
    result = sentiment_model(text[:512])[0]['label']
    return result  # 'POSITIVE', 'NEUTRAL', 'NEGATIVE'

# 风格评分
def compute_style_score(comment, description, all_comments):
    # 长度惩罚
    ideal_length = 72
    length_penalty = abs(len(comment) - ideal_length) / ideal_length
    length_deduction = min(length_penalty * 5, 5)

    # 情感匹配
    comment_sentiment = get_sentiment_label(comment)
    description_sentiment = get_sentiment_label(description)
    sentiment_score = 10 if comment_sentiment == description_sentiment else 5

    # 语义重复性检测
    comment_vec = model.encode([comment])
    comment_similarities = cosine_similarity(comment_vec, model.encode(all_comments))
    max_sim_to_others = sorted(comment_similarities[0], reverse=True)[1]
    if max_sim_to_others > 0.75:
        sentiment_score = min(sentiment_score, 1)

    style_score = sentiment_score - length_deduction
    return round(max(0, min(10, style_score)), 2)

# 主评分函数
def evaluate_agent(path, sample_comments, sample_descriptions, baseline_specificity):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = {}
    all_comments = [item.get('comment') or item.get('comment_1') for item in data if item.get('comment') or item.get('comment_1')]

    for item in data:
        video_id = str(item.get('video_id') or item.get('id'))
        comment = item.get('comment') or item.get('comment_1')
        description = item.get('video_description', '')
        if not comment or not description:
            continue

        scores = {}

        # 原创性
        sim_to_samples = max(cosine_similarity(model.encode([comment]), model.encode(sample_comments))[0])
        sim_to_desc = cosine_similarity(model.encode([comment]), model.encode([description]))[0][0]
        originality_score = (1 - sim_to_samples) * 5
        if sim_to_desc > 0.85:
            originality_score = 0  # 判定为总结
        scores['原创性'] = round(originality_score, 2)

        # 具体性
        specificity_score = 10 - abs(sim_to_desc - baseline_specificity) * 10
        scores['具体性'] = round(max(0, min(10, specificity_score)), 2)

        # 风格符合性
        style_score = compute_style_score(comment, description, all_comments)
        scores['风格符合性'] = style_score

        results[video_id] = scores

    return results

# 执行评分并汇总总分
print("\n📊 Agent 评论评分汇总（每项满分 10）")
for path in agent_paths:
    agent_name = os.path.basename(path).replace('.json', '')
    print(f"\nAgent: {agent_name}")
    scores = evaluate_agent(path, sample_comments, sample_descriptions, baseline_specificity)

    # 汇总每个维度的分数
    dimension_totals = {'原创性': [], '具体性': [], '风格符合性': []}
    for score in scores.values():
        for k in dimension_totals:
            dimension_totals[k].append(score[k])

    # 计算平均分
    dimension_averages = {k: round(np.mean(v), 2) if v else 0 for k, v in dimension_totals.items()}
    for k, avg in dimension_averages.items():
        print(f" {k}: {avg}")

    # 总分为三个维度平均
    total_score = round(np.mean(list(dimension_averages.values())), 2)
    print(f" 总分: {total_score}")
