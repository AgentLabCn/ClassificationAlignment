import json
import re
import pandas as pd
import Levenshtein
from itertools import product

# ---------- 字符串处理函数（不变） ----------
def clean_text(text: str) -> str:
    """预处理：删除数字、标点，保留中文括号"""
    text = re.sub(r'[0-9、，。%]', '', text)
    text = re.sub(r'\s+', '', text)
    text = text.lower()
    return text

def normalized_levenshtein_sim(s1: str, s2: str) -> float:
    """归一化莱文斯坦相似度"""
    s1c = clean_text(s1)
    s2c = clean_text(s2)
    dist = Levenshtein.distance(s1c, s2c)
    maxlen = max(len(s1c), len(s2c))
    return 1.0 if maxlen == 0 else 1 - dist / maxlen

# ---------- 核心处理函数 ----------
def process_json(gpc_data, gb_data, threshold: float):
    """
    对两个类别列表进行两两匹配，计算相似度并生成标签
    :param gpc_data: GPC 类别列表，每个元素为字典
    :param gb_data:  GB 类别列表，每个元素为字典
    :param threshold: 相似度阈值
    :return: DataFrame 包含所有配对及结果
    """
    rows = []
    for gpc_item, gb_item in product(gpc_data, gb_data):
        gpc_name = gpc_item.get('name', '').strip()
        gb_name = gb_item.get('name', '').strip()
        if gpc_name and gb_name:
            sim = normalized_levenshtein_sim(gpc_name, gb_name)
            label = "相关" if sim >= threshold else "无关"
        else:
            sim = None
            label = ""
        rows.append({
            'gpc_id': gpc_item.get('id', ''),
            'gpc_name': gpc_name,
            'gpc_path': gpc_item.get('path', ''),
            'gb_id': gb_item.get('id', ''),
            'gb_name': gb_name,
            'gb_path': gb_item.get('path', ''),
            'similarity': sim,
            'label_zh': label
        })
    return pd.DataFrame(rows)

# ---------- 主程序 ----------
if __name__ == "__main__":
    # ===== 配置区域 =====
    GPC_JSON = "data/GPC.json"          # GPC 类别 JSON 文件路径
    GB_JSON = "data/GB.json"            # GB 类别 JSON 文件路径
    OUTPUT_EXCEL = "result/baseline_1/matching_result_0.80.xlsx"
    THRESHOLD = 0.80  # main configuration (paper Section 4.1.3); alternative thresholds in Appendix B, Table B1

    # ===== 读取 JSON =====
    try:
        with open(GPC_JSON, 'r', encoding='utf-8') as f:
            gpc_data = json.load(f)
        with open(GB_JSON, 'r', encoding='utf-8') as f:
            gb_data = json.load(f)
    except FileNotFoundError as e:
        print(f"文件未找到：{e}")
        exit(1)

    # 确保数据为列表（若为单个对象则包装成列表）
    if not isinstance(gpc_data, list):
        gpc_data = [gpc_data]
    if not isinstance(gb_data, list):
        gb_data = [gb_data]

    print(f"GPC 类别数：{len(gpc_data)}，GB 类别数：{len(gb_data)}")
    print(f"将生成 {len(gpc_data) * len(gb_data)} 对匹配结果")

    # ===== 处理 =====
    df_result = process_json(gpc_data, gb_data, THRESHOLD)

    # ===== 写入 Excel =====
    df_result.to_excel(OUTPUT_EXCEL, index=False)

    # ===== 统计信息 =====
    related = (df_result['label_zh'] == '相关').sum()
    unrelated = (df_result['label_zh'] == '无关').sum()
    empty = (df_result['label_zh'] == '').sum()
    print("\n===== 处理完成 =====")
    print(f"总配对数：{len(df_result):,}")
    print(f"相关（≥{THRESHOLD}）：{related:,}")
    print(f"无关：{unrelated:,}")
    print(f"空值/缺失：{empty:,}")
    print(f"结果已保存至：{OUTPUT_EXCEL}")