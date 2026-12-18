import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ========== 配置（固定为推荐参数） ==========
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'   # 国内镜像加速

SOURCE_JSON = "data/GPC.json"           # 源体系（GPC）JSON 文件（即 data/food/Food_Safety_Classification_System.json）
TARGET_JSON = "data/GB.json"             # 目标体系（GB）JSON 文件（即 data/food/Food_Additive_Classification_System_GB_2760-2014.json）
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"   # 支持中文的多语言模型
TOP_K = 10                             # 每个源类别保留的候选目标数（主配置，论文 4.1.3 节；替代设置见附录 B 表 B4）
THRESHOLD = 0.5                           # 余弦相似度阈值（低于此值不保留；主配置，论文 4.1.3 节）
OUTPUT_JSON = "sbert_mappings.json"       # 输出结果文件

# ========== 读取 JSON 节点 ==========
with open(SOURCE_JSON, 'r', encoding='utf-8') as f:
    source_data = json.load(f)
with open(TARGET_JSON, 'r', encoding='utf-8') as f:
    target_data = json.load(f)

source_ids = [item['id'] for item in source_data]
source_labels = [item['name'] for item in source_data]
target_ids = [item['id'] for item in target_data]
target_labels = [item['name'] for item in target_data]

print(f"源类别数: {len(source_labels)}")
print(f"目标类别数: {len(target_labels)}")

# ========== 加载模型并编码 ==========
print("加载 SBERT 模型...")
model = SentenceTransformer(MODEL_NAME)

print("编码源标签...")
source_embeddings = model.encode(source_labels, show_progress_bar=True)
print("编码目标标签...")
target_embeddings = model.encode(target_labels, show_progress_bar=True)

# ========== 计算相似度并生成候选 ==========
print("计算相似度矩阵...")
similarity_matrix = cosine_similarity(source_embeddings, target_embeddings)

candidate_mappings = []
for i, src_id in enumerate(source_ids):
    scores = similarity_matrix[i]
    # 取 TOP_K 个最高分索引
    top_indices = np.argsort(scores)[-TOP_K:][::-1]
    for j in top_indices:
        score = scores[j]
        if score < THRESHOLD:
            continue
        candidate_mappings.append({
            "source_id": src_id,
            "source_label": source_labels[i],
            "target_id": target_ids[j],
            "target_label": target_labels[j],
            "score": float(score)
        })

print(f"生成 {len(candidate_mappings)} 个候选映射")

# ========== 保存结果 ==========
with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(candidate_mappings, f, ensure_ascii=False, indent=2)

print(f"结果已保存至 {OUTPUT_JSON}")