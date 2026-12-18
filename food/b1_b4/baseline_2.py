#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import json
import subprocess
import os
import sys
from owlready2 import *


LOG_MAP_JAR = "target/logmap-matcher-4.0.jar"   # LogMap JAR 路径
PARAMETERS_FILE = "parameters.txt"              # 参数文件（可选，但推荐保留）
OUTPUT_DIR = "result/baseline_2"                           # 输出目录


def json_to_owl(json_file, output_owl, onto_iri):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict):
        nodes = list(data.values())
    else:
        nodes = data

    onto = get_ontology(onto_iri)
    with onto:
        Root = types.new_class("Root", (Thing,))
        Root.label.append("根类别")

        class_dict = {}
        for node in nodes:
            node_id = node['id']
            name = node.get('name', node_id)
            desc = node.get('description', '')
            class_name = node_id.replace('-', '_').replace(' ', '_')
            cls = types.new_class(class_name, (Thing,))
            cls.label.append(name)
            if desc:
                cls.comment.append(desc)
            class_dict[node_id] = cls

        for node in nodes:
            node_id = node['id']
            parent_id = node.get('parent_id')
            if parent_id and parent_id in class_dict:
                class_dict[node_id].is_a.append(class_dict[parent_id])
            else:
                class_dict[node_id].is_a.append(Root)

    onto.save(file=output_owl, format="rdfxml")
    print(f"✅ OWL 已生成: {output_owl}，共 {len(class_dict)} 个类别")

def run_logmap(owl1, owl2, out_dir):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    deps_dir = "target/java-dependencies"
    if not os.path.exists(deps_dir):
        print(f"⚠️ 依赖库目录不存在: {deps_dir}，尝试使用 target/lib")
        deps_dir = "target/lib"
        if not os.path.exists(deps_dir):
            print("❌ 找不到依赖库目录，请确认 LogMap 已正确构建")
            sys.exit(1)

    jar_files = glob.glob(os.path.join(deps_dir, "*.jar"))
    if not jar_files:
        print(f"❌ 依赖库目录 {deps_dir} 中没有 JAR 文件")
        sys.exit(1)
    classpath = f"target/logmap-matcher-4.0.jar:{':'.join(jar_files)}"  # macOS/Linux 用 ':' 分隔

    cmd = [
        "java",
        "--add-opens", "java.base/java.lang=ALL-UNNAMED",
        "-cp", classpath,
        "uk.ac.ox.krr.logmap2.LogMap2_CommandLine",  # 主类全名
        "MATCHER",
        f"file:{os.path.abspath(owl1)}",
        f"file:{os.path.abspath(owl2)}",
        os.path.abspath(out_dir) + "/",
        "true"
    ]
    print("🚀 正在运行 LogMap...")
    print(" ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("❌ LogMap 运行失败！")
        if result.stderr:
            print(result.stderr)
        if result.stdout:
            print(result.stdout)
        sys.exit(1)
    print("✅ LogMap 匹配完成")
    if result.stdout:
        print(result.stdout)

def load_json_name_mapping(json_file):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict):
        nodes = list(data.values())
    else:
        nodes = data
    return {node['id']: node.get('name', node['id']) for node in nodes}

def post_process(output_dir, json1, json2):
    mapping_file = os.path.join(output_dir, "logmap_mappings.txt")
    if not os.path.exists(mapping_file):
        print(f"⚠️ 未找到映射文件: {mapping_file}")
        return

    name_map1 = load_json_name_mapping(json1)
    name_map2 = load_json_name_mapping(json2)

    out_file = os.path.join(output_dir, "logmap_mappings_with_names.txt")
    with open(mapping_file, 'r', encoding='utf-8') as f_in, \
         open(out_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            parts = line.split('|')
            if len(parts) < 5:
                continue
            iri1, iri2, rel, conf, typ = parts
            id1 = iri1.split('#')[-1]
            id2 = iri2.split('#')[-1]
            name1 = name_map1.get(id1, id1)
            name2 = name_map2.get(id2, id2)
            f_out.write(f"{name1}|{name2}|{rel}|{conf}|{typ}\n")
    print(f"📄 带名称的映射已保存: {out_file}")

def main(json_gpc, json_gb):

    owl_gpc = "gpc.owl"
    owl_gb = "gb.owl"
    json_to_owl(json_gpc, owl_gpc, "http://example.com/gpc")
    json_to_owl(json_gb, owl_gb, "http://example.com/gb2760")


    run_logmap(owl_gpc, owl_gb, OUTPUT_DIR)


    post_process(OUTPUT_DIR, json_gpc, json_gb)

    print("🎉 全部完成！")

if __name__ == "__main__":

    if len(sys.argv) != 3:
        print("用法: python run_logmap.py <gpc.json> <gb.json>")
        sys.exit(1)
    gpc_json = sys.argv[1]
    gb_json = sys.argv[2]
    main(gpc_json, gb_json)