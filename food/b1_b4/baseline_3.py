import os
import subprocess
import sys
import json
import re
import csv
import numpy as np
from rdflib import Graph, Namespace, OWL, RDFS, RDF, Literal
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from gensim.models import Word2Vec

# ========== 用户配置 ==========
JSON1 = "data/GPC.json"
JSON2 = "data/GB.json"
ONTOLOGY_URI1 = "http://example.org/food_safety"
ONTOLOGY_URI2 = "http://example.org/food_additive"
OWL1 = "food_safety.owl"
OWL2 = "food_additive.owl"
SEED_TSV = "seed_mappings.tsv"

BASE_OUTPUT_DIR = "result/baseline_3"

# 真正的 8 组基础参数（去掉重复训练）
# Main configuration: (depth=2, emb=100, iter=70) with threshold 0.65
# (paper Section 4.1.3; full grid reported in Appendix B, Table B3)
BASE_COMBINATIONS = [
    (2, 100, 70), (2, 200, 70),
    (4, 100, 70), (4, 200, 70),
    (6, 100, 70), (6, 200, 70),
    (8, 100, 70), (8, 200, 70)
]

# 6 个待测试的相似度阈值
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]


# ============================================

def json_to_owl(json_file, ontology_uri, output_owl):
    """将 JSON 分类体系转换为 OWL 文件"""
    print(f"转换 {json_file} -> {output_owl}")
    g = Graph()
    ex = Namespace(ontology_uri + "#")
    g.bind("ex", ex)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    nodes = {}
    for item in data:
        node_id = item.get('id') or item.get('code')
        if not node_id:
            continue
        uri = ex[node_id]
        nodes[node_id] = uri
        g.add((uri, RDF.type, OWL.Class))
        name = item.get('name', '')
        if name:
            g.add((uri, RDFS.label, Literal(name, lang='zh')))
        desc = item.get('description', '')
        if desc:
            g.add((uri, RDFS.comment, Literal(desc, lang='zh')))
    for item in data:
        child_id = item.get('id') or item.get('code')
        parent_id = item.get('parent_id')
        if not child_id or not parent_id:
            continue
        if child_id in nodes and parent_id in nodes:
            g.add((nodes[child_id], RDFS.subClassOf, nodes[parent_id]))
    g.serialize(destination=output_owl, format='pretty-xml')
    print(f"OWL 文件已生成: {output_owl}")


def generate_seed_mappings(json1, json2, ontology_uri1, ontology_uri2, output_tsv):
    """生成种子映射 TSV（基于归一化名称匹配）"""
    print("生成种子映射...")

    def normalize(name):
        if not name:
            return ""
        name = re.sub(r'[（(].*?[）)]', '', name)
        name = re.sub(r'[、，,、\s]', '', name)
        return name.lower().strip()

    def get_id(item):
        return item.get('id') or item.get('code')

    with open(json1, 'r', encoding='utf-8') as f:
        data1 = json.load(f)
    with open(json2, 'r', encoding='utf-8') as f:
        data2 = json.load(f)
    name_to_id1 = {}
    for item in data1:
        name = item.get('name')
        node_id = get_id(item)
        if name and node_id:
            name_to_id1[normalize(name)] = node_id
    name_to_id2 = {}
    for item in data2:
        name = item.get('name')
        node_id = get_id(item)
        if name and node_id:
            name_to_id2[normalize(name)] = node_id
    common = set(name_to_id1.keys()) & set(name_to_id2.keys())
    print(f"找到 {len(common)} 个归一化名称匹配")
    ex1 = Namespace(ontology_uri1 + "#")
    ex2 = Namespace(ontology_uri2 + "#")
    with open(output_tsv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='\t')
        for name in common:
            code1 = name_to_id1[name]
            code2 = name_to_id2[name]
            uri1 = str(ex1[code1])
            uri2 = str(ex2[code2])
            writer.writerow([uri1, uri2, 1.0])
    print(f"种子映射 TSV 生成: {output_tsv}")


def create_config(config_file, owl1, owl2, seed_tsv, cache_dir, walk_depth, embed_size, iteration):
    """生成 OWL2Vec4OA 配置文件"""
    print(f"生成配置文件: {config_file} (depth={walk_depth}, emb={embed_size}, iter={iteration})")
    abs_cache_dir = os.path.abspath(cache_dir)
    config_content = f"""[BASIC]
ontology_file1 = {os.path.abspath(owl1)}
ontology_file2 = {os.path.abspath(owl2)}
mapping = {os.path.abspath(seed_tsv)}
ontology_file = {os.path.abspath("projection.owl")}
confidence_threshold = 0.8
seed_entities_on_mapping = yes

[DOCUMENT]
cache_dir = {abs_cache_dir}
ontology_projection = yes
projection_only_taxonomy = no
multiple_labels = yes
avoid_owl_constructs = no
save_document = yes
axiom_reasoner = none
walker = mapping4vec
walk_depth = {walk_depth}
number_of_walks = 100
walk_length = 100
URI_Doc = yes
Lit_Doc = yes
Mix_Doc = no

[MODEL]
embed_size = {embed_size}
iteration = {iteration}
window = 5
min_count = 1
negative = 25
seed = 42
"""
    with open(config_file, 'w') as f:
        f.write(config_content)


def run_owl2vec(config_file):
    """运行 OWL2Vec_Standalone1.py"""
    print("运行 OWL2Vec4OA...")
    cmd = [sys.executable, "OWL2Vec_Standalone1.py", "--config_file", config_file]
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        raise RuntimeError("OWL2Vec4OA 运行失败")
    print("OWL2Vec4OA 运行完成")


def extract_vectors(cache_dir, model_file=None):
    """从二进制模型提取实体向量"""
    if model_file is None:
        import glob
        bins = sorted(glob.glob(os.path.join(cache_dir, "output_*.bin")))
        if bins:
            model_path = bins[0]
        else:
            raise FileNotFoundError("找不到 output_*.bin")
    else:
        model_path = os.path.join(cache_dir, model_file)

    model = Word2Vec.load(model_path)
    entities_file = os.path.join(cache_dir, "entities.txt")

    with open(entities_file, 'r', encoding='utf-8') as f:
        entities = [line.strip() for line in f if line.strip()]

    out_file = os.path.join(cache_dir, "entity_vectors.txt")
    count = 0
    with open(out_file, 'w', encoding='utf-8') as f:
        for ent in entities:
            if ent in model.wv:
                vec = model.wv[ent]
                f.write(f"{ent} {' '.join(map(str, vec))}\n")
                count += 1
    print(f"提取了 {count} 个实体向量到 {out_file}")
    return out_file


def generate_full_relations_multi_threshold(entity_vectors, json1, json2, ontology_uri1, ontology_uri2, output_dir):
    """生成全量关系（一次性计算相似度，循环不同阈值输出结果）"""
    print(f"生成全量关系 (多阈值) 到 {output_dir} ...")
    entity_vec = {}
    with open(entity_vectors, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            uri = parts[0]
            vec = np.array([float(x) for x in parts[1:]])
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            entity_vec[uri] = vec

    def load_info(json_file, uri_base):
        info = {}
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for item in data:
            node_id = item.get('id') or item.get('code')
            name = item.get('name', node_id)
            uri = f"{uri_base}#{node_id}"
            info[uri] = (node_id, name)
        return info

    info1 = load_info(json1, ontology_uri1)
    info2 = load_info(json2, ontology_uri2)
    all_uris1 = list(info1.keys())
    all_uris2 = list(info2.keys())

    has_vec1 = [uri for uri in all_uris1 if uri in entity_vec]
    has_vec2 = [uri for uri in all_uris2 if uri in entity_vec]

    # 优化：用字典查找索引，避免 O(N^2) 的 list.index()
    idx1_map = {uri: i for i, uri in enumerate(has_vec1)}
    idx2_map = {uri: j for j, uri in enumerate(has_vec2)}

    print(f"体系A: 总 {len(all_uris1)}, 有向量 {len(has_vec1)}")
    print(f"体系B: 总 {len(all_uris2)}, 有向量 {len(has_vec2)}")

    # 只算一次相似度矩阵
    if has_vec1 and has_vec2:
        mat1 = np.array([entity_vec[uri] for uri in has_vec1])
        mat2 = np.array([entity_vec[uri] for uri in has_vec2])
        sim_matrix = cosine_similarity(mat1, mat2)
    else:
        sim_matrix = None

    # 为每个阈值准备一个文件句柄
    file_handles = {}
    for th in THRESHOLDS:
        tsv_path = os.path.join(output_dir, f"full_equiv_relations_th{th:.2f}.tsv")
        f = open(tsv_path, 'w', encoding='utf-8')
        f.write("Source_ID\tSource_Name\tTarget_ID\tTarget_Name\tSimilarity\tLabel\n")
        file_handles[th] = f

    count = 0
    for uri_a in all_uris1:
        id_a, name_a = info1[uri_a]
        for uri_b in all_uris2:
            id_b, name_b = info2[uri_b]

            if sim_matrix is not None and uri_a in idx1_map and uri_b in idx2_map:
                idx1 = idx1_map[uri_a]
                idx2 = idx2_map[uri_b]
                sim = sim_matrix[idx1, idx2]
            else:
                sim = -1.0

            # 写入各个阈值的文件
            for th in THRESHOLDS:
                if sim == -1.0:
                    label = "no_vector"
                else:
                    label = "equivalent" if sim >= th else "non_equivalent"

                file_handles[th].write(f"{id_a}\t{name_a}\t{id_b}\t{name_b}\t{sim:.6f}\t{label}\n")

            count += 1
            if count % 100000 == 0:
                print(f"已处理 {count} 对...")

    # 关闭所有文件
    for f in file_handles.values():
        f.close()
    print(f"全量关系已生成，共 {count} 对 (每个阈值一个文件)")


def main():
    if not os.path.exists(OWL1):
        json_to_owl(JSON1, ONTOLOGY_URI1, OWL1)
    if not os.path.exists(OWL2):
        json_to_owl(JSON2, ONTOLOGY_URI2, OWL2)

    if not os.path.exists(SEED_TSV):
        generate_seed_mappings(JSON1, JSON2, ONTOLOGY_URI1, ONTOLOGY_URI2, SEED_TSV)

    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

    total_runs = len(BASE_COMBINATIONS)
    for run_idx, (depth, emb, iters) in enumerate(BASE_COMBINATIONS):
        print(f"\n{'=' * 60}")
        print(f"🚀 开始运行第 {run_idx + 1}/{total_runs} 组: walk_depth={depth}, embed_size={emb}, iteration={iters}")
        print(f"{'=' * 60}\n")

        folder_name = f"depth{depth}_emb{emb}_iter{iters}"
        run_dir = os.path.join(BASE_OUTPUT_DIR, folder_name)
        os.makedirs(run_dir, exist_ok=True)

        run_config_file = os.path.join(run_dir, "my_config.cfg")
        run_cache_dir = os.path.join(run_dir, "cache")
        run_entity_vectors = os.path.join(run_cache_dir, "entity_vectors.txt")

        os.makedirs(run_cache_dir, exist_ok=True)

        create_config(run_config_file, OWL1, OWL2, SEED_TSV, run_cache_dir, depth, emb, iters)

        # 1. 训练：如果已经有向量文件，则跳过耗时的训练
        if not os.path.exists(run_entity_vectors):
            run_owl2vec(run_config_file)
            extract_vectors(run_cache_dir)
        else:
            print(f"检测到已有向量文件 {run_entity_vectors}，跳过 OWL2Vec4OA 运行")

        # 2. 生成结果：多阈值输出
        # 因为这一步算得极快，且涉及多个阈值文件，直接每次重算覆盖即可
        generate_full_relations_multi_threshold(
            run_entity_vectors, JSON1, JSON2, ONTOLOGY_URI1, ONTOLOGY_URI2, run_dir
        )

    print("\n=== 全部实验完成 ===")
    print(f"所有结果均已保存在 {BASE_OUTPUT_DIR} 目录中。")


if __name__ == "__main__":
    main()