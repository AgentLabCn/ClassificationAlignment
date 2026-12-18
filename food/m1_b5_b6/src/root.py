import json
import time
import os
import meter
import re
from typing import List, Dict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ====================== 全局计时 ======================
_PROGRAM_START = time.time()
# ====================================================

# ====================== 配置 ======================
MODEL_PATH = "models/Qwen3-8B"

TAXONOMY_A_FILE = "data/GPC.json"
TAXONOMY_B_FILE = "data/GB.json"

OUTPUT_FILE = "roots80.json"

# 严格度：阈值 = 50 + STRICTNESS * 5
# 现在阈值含义：模型说"无映射"时，置信度 >= 阈值才允许剪枝
STRICTNESS = 6
CONFIDENCE_THRESHOLD = 50 + STRICTNESS * 5
# ====================================================

PRUNING_PROMPT = """
你是食品分类体系语义分析专家。
⚠️ 核心任务：**只判断这两个大类下面的所有子节点之间，是否存在任何映射关系**
⚠️ 注意：不要判断这两个大类本身的关系，只判断它们的子节点之间的关系

============================================================
输出分两部分：映射判断 + 置信度
============================================================

【第一部分：映射】
输出"有"或"无"：
- 有 = 你认为这两个大类的子节点之间存在映射关系（哪怕只是潜在可能）
- 无 = 你认为这两个大类的子节点之间不存在映射关系

【第二部分：置信度】
输出一个 50~100 的整数，表示你对自己刚才那个映射判断的**确定程度**：
- 如果答"有"，置信度 = 你有多确定"存在映射"
- 如果答"无"，置信度 = 你有多确定"不存在映射"

⚠️ 两种情况方向一致：**分数越高 = 你越确定自己的判断；分数越低 = 你越不确定。**

示例：
- 有 + 100 → 非常确定有映射
- 有 + 50  → 可能有一点映射，但不确定
- 无 + 100 → 非常确定无映射
- 无 + 50  → 倾向于无映射，但不完全确定

============================================================
判定规则（严格执行）
============================================================
1. 两个大类名称完全相同（含仅标点差异）→ 映射：有，置信度：100
2. 任一名称含"其他"/"其它"（兜底类目）→ 映射：有，置信度：100
3. 只要存在任何一点点可能性某个子节点可能有映射 → 映射：有
4. 只有当你非常确定所有子节点之间都没有任何映射可能 → 映射：无



============================================================
⚠️ 特别强调
============================================================
置信度永远表示"你对自己判断的确定程度"，与"有/无"的方向无关。
理由的方向必须和映射判断一致：
- 理由里出现"包含 / 重叠 / 相似 / 同义 / 有交集 / 存在映射" → 映射：有
- 理由里出现"完全不同 / 无交集 / 分属不同领域 / 不存在映射" → 映射：无

类别A：
名称：{category_a_name}
路径：{category_a_path}
描述：{category_a_description}

类别B：
名称：{category_b_name}
路径：{category_b_path}
描述：{category_b_description}

严格按以下格式输出，不要添加任何其他内容：
映射：有/无
置信度：0-100
理由：一句话说明
"""

# ---------- 本地模型加载 ----------
print("正在加载本地模型...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map={"": "cuda:0"},
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    attn_implementation="sdpa",
)
model.eval()
print(f"模型加载完成！device={model.device} dtype={next(model.parameters()).dtype}", flush=True)


def call_local_model(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]

    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        messages = [{"role": "user", "content": prompt + "\n/no_think"}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        meter.call()
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True,
    ).strip()

    print("=" * 60, flush=True)
    print("[RAW RESPONSE]", flush=True)
    print(response, flush=True)
    print("=" * 60, flush=True)

    return response


def load_json(file_path: str) -> List[Dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, file_path: str):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------- 名称兜底辅助函数 ----------
def _normalize_name(s: str) -> str:
    s = re.sub(r"[（(].*?[)）]", "", s)
    s = re.sub(r"[，,。、；;：:\s\-_/]", "", s)
    return s


def _is_same_or_similar(a: str, b: str) -> bool:
    na, nb = _normalize_name(a), _normalize_name(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if na in nb or nb in na:
        return True
    set_a, set_b = set(na), set(nb)
    union = len(set_a | set_b)
    if union == 0:
        return False
    return len(set_a & set_b) / union >= 0.8


def _has_other(name: str) -> bool:
    return "其他" in name or "其它" in name


def parse_response(response: str, a_name: str = "", b_name: str = "") -> Dict:
    """
    解析模型输出：
      映射：有/无
      置信度：0-100（对我这个判断的确定程度）
    剪枝规则：映射=无 且 置信度 >= 阈值 → 剪枝
    另有两条名称兜底，优先于模型输出。
    """
    res = {"has_mapping": True, "confidence": 0, "reason": "",
           "parsed_ok": False, "should_keep": True}

    if not response:
        res["reason"] = "[空输出，保守保留]"
        return res

    text = response.replace("*", "").replace("“", "").replace("”", "")
    text = text.replace(":", "：").strip()
    res["confidence_present"] = False

    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("映射："):
            ans = line.replace("映射：", "").strip()
            res["has_mapping"] = "有" in ans
            res["parsed_ok"] = ("有" in ans) != ("无" in ans)
        elif line.startswith("置信度："):
            m = re.search(r"\d+", line)
            if m:
                res["confidence"] = int(m.group())
                res["confidence_present"] = True
        elif line.startswith("理由："):
            res["reason"] = line.replace("理由：", "").strip()

    # 解析失败：保守保留
    if not res["parsed_ok"] or not res.get("confidence_present", False):
        res["parsed_ok"] = False
        res["reason"] = "[解析失败，保守保留] " + response[:100]
        return res

    # ---------- 兜底1：名称相同 / 高度相似 ----------
    if _is_same_or_similar(a_name, b_name):
        res["should_keep"] = True
        res["has_mapping"] = True
        res["reason"] = "[规则1兜底:名称相同/相似] " + res["reason"]
        return res

    # ---------- 兜底2：含"其他"/"其它" ----------
    if _has_other(a_name) or _has_other(b_name):
        res["should_keep"] = True
        res["has_mapping"] = True
        res["reason"] = "[规则2兜底:含'其他'] " + res["reason"]
        return res

    # ---------- 正常决策：仅"无映射" + 置信度达标 才剪枝 ----------
    if (not res["has_mapping"]) and res["confidence"] >= CONFIDENCE_THRESHOLD:
        res["should_keep"] = False
    else:
        res["should_keep"] = True
    return res


# ====================== 核心功能 ======================
def get_top_nodes(all_nodes: List[Dict]) -> List[Dict]:
    return [node for node in all_nodes if node.get("parent_id") is None]


def count_all_children(top_node_id: str, all_nodes: List[Dict]) -> int:
    count = 0
    stack = [top_node_id]

    while stack:
        current_id = stack.pop()
        count += 1
        for node in all_nodes:
            if node.get("parent_id") == current_id:
                stack.append(node["id"])

    return count


# ------------------------------ 主流程 ------------------------------
def main():
    print("=" * 70, flush=True)
    print(" 全量分类体系剪枝 - 本地模型版本（映射判断+置信度） ".center(70), flush=True)
    print(f"严格度：{STRICTNESS} | 剪枝阈值：{CONFIDENCE_THRESHOLD}%", flush=True)
    print(f"模型路径：{MODEL_PATH}", flush=True)
    print("=" * 70, flush=True)

    tax_a_all = load_json(TAXONOMY_A_FILE)
    tax_b_all = load_json(TAXONOMY_B_FILE)

    top_a = get_top_nodes(tax_a_all)
    top_b = get_top_nodes(tax_b_all)

    print(f"分类A 总节点数：{len(tax_a_all)}", flush=True)
    print(f"分类B 总节点数：{len(tax_b_all)}", flush=True)
    print(f"顶层节点 A：{len(top_a)} 个", flush=True)
    print(f"顶层节点 B：{len(top_b)} 个", flush=True)

    original_total_pairs = len(tax_a_all) * len(tax_b_all)
    print(f"原始全层级总配对：{original_total_pairs:,} 对\n", flush=True)

    a_node_count = {node["id"]: count_all_children(node["id"], tax_a_all) for node in top_a}
    b_node_count = {node["id"]: count_all_children(node["id"], tax_b_all) for node in top_b}

    # A restart can reuse completed judgments for individual ordered root pairs.

    results = []
    total_cut_pairs = 0
    total_pairs = len(top_a) * len(top_b)
    done = 0

    for a_node in top_a:
        a_id = a_node["id"]
        a_name = a_node["name"]
        a_total = a_node_count[a_id]

        for b_node in top_b:
            b_id = b_node["id"]
            b_name = b_node["name"]
            b_total = b_node_count[b_id]

            done += 1
            print(f"[{done}/{total_pairs}] A={a_name} | B={b_name}", flush=True)

            prompt = PRUNING_PROMPT.format(
                category_a_name=a_node["name"],
                category_a_path=a_node["path"],
                category_a_description=a_node.get("description", ""),
                category_b_name=b_node["name"],
                category_b_path=b_node["path"],
                category_b_description=b_node.get("description", "")
            )

            t0 = time.time()
            resp = meter.fetch((a_id,b_id))
            if resp is None:
                def valid_response(text):
                    result = parse_response(text, a_name, b_name)
                    return result["parsed_ok"] and 0 <= result["confidence"] <= 100
                resp = meter.retry_item((a_id,b_id), lambda: call_local_model(prompt), valid_response)
                if valid_response(resp):
                    meter.store((a_id,b_id),resp)
                else:
                    print(f"解析失败，未存入断点：{a_id} {b_id} {resp[:200]}",flush=True)
            parsed = parse_response(resp, a_name, b_name)
            print(f"[debug] 推理耗时 {time.time()-t0:.1f}s", flush=True)
            cut = a_total * b_total if not parsed["should_keep"] else 0
            total_cut_pairs += cut

            mapping_str = "有" if parsed["has_mapping"] else "无"
            print("-" * 90, flush=True)
            print(f"A：{a_name} (整分支共 {a_total} 个节点)", flush=True)
            print(f"B：{b_name} (整分支共 {b_total} 个节点)", flush=True)
            print(f"映射：{mapping_str} | 置信度：{parsed['confidence']} | 阈值：{CONFIDENCE_THRESHOLD} | "
                  f"状态：{'✅ 保留' if parsed['should_keep'] else '❌ 剪枝'} | 本次减少：{cut} 对",
                  flush=True)
            print(f"理由：{parsed['reason']}", flush=True)
            print("-" * 90 + "\n", flush=True)

            results.append({
                "a_id": a_id,
                "a_name": a_name,
                "a_total_nodes": a_total,
                "b_id": b_id,
                "b_name": b_name,
                "b_total_nodes": b_total,
                "has_mapping": parsed["has_mapping"],
                "should_keep": parsed["should_keep"],
                "confidence": parsed["confidence"],
                "reason": parsed["reason"], "raw": resp, "parsed_ok": parsed["parsed_ok"],
                "cut_pairs": cut
            })
            save_json(results, OUTPUT_FILE)
            time.sleep(0.2)

    final_remaining = original_total_pairs - total_cut_pairs
    cut_rate = (total_cut_pairs / original_total_pairs) * 100 if original_total_pairs else 0

    total_wall = time.time() - _PROGRAM_START

    print("\n" + "=" * 70, flush=True)
    print("📊 最终全量配对统计", flush=True)
    print(f"原始总配对数：{original_total_pairs:,} 对", flush=True)
    print(f"✅ 剪枝总共减少：{total_cut_pairs:,} 对", flush=True)
    print(f"✅ 最终剩余配对：{final_remaining:,} 对", flush=True)
    print(f"剪枝比例：{cut_rate:.2f}%", flush=True)
    print(f"⏱️  程序总耗时：{total_wall:.2f} 秒（{total_wall/60:.2f} 分钟 / {total_wall/3600:.2f} 小时）", flush=True)
    print(f"结果已保存：{OUTPUT_FILE}", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()