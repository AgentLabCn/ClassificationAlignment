# Inference functions adapted from the three supplied M1 scripts.
import re
from typing import Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_path, device):
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map={"": device},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()


STRICTNESS = 6

CONFIDENCE_THRESHOLD = 50 + STRICTNESS * 5

PRUNING_PROMPT = """
你是大学课程目录分类体系的语义分析专家。类别A来自 源目录，类别B来自 目标目录。映射指课程类别范围等价或一方是另一方的子类。
判断两个分支中是否可能存在至少一对等价或上下位类别。分支包括起点类别本身及其后代；叶类别也代表一个可匹配类别。
课程目录可按学科、教学层次或开课单位组织。两类课程共享学科或开课单位，只能提示主题接近；判断上下位时须核对一类课程的范围是否整体落入另一类。

============================================================
输出分两部分：映射判断 + 置信度
============================================================

【第一部分：映射】
输出"有"或"无"：
- 有 = 你认为这两个分支的类别之间存在映射关系（哪怕只是潜在可能）
- 无 = 你认为这两个分支的类别之间不存在映射关系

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
2. 任一名称含"其他"/"其它"或独立英文词 other/others（兜底类目）→ 映射：有，置信度：100
3. 只要存在任何一点点可能性某个类别可能有映射 → 映射：有
4. 只有当你非常确定两个分支的所有类别之间都没有任何映射可能 → 映射：无



============================================================
⚠️ 特别强调
============================================================
置信度永远表示"你对自己判断的确定程度"，与"有/无"的方向无关。
理由的方向必须和映射判断一致：
- 理由里出现"包含 / 重叠 / 相似 / 同义 / 有交集 / 存在映射" → 映射：有
- 理由里出现"完全不同 / 无交集 / 分属不同领域 / 不存在映射" → 映射：无

源目录 类别A：
名称：{category_a_name}
路径：{category_a_path}
描述：{category_a_description}

目标目录 类别B：
名称：{category_b_name}
路径：{category_b_path}
描述：{category_b_description}

严格按以下格式输出，不要添加任何其他内容：
映射：有/无
置信度：50-100
理由：一句话说明
"""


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
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1] :],
        skip_special_tokens=True,
    ).strip()

    print("=" * 60, flush=True)
    print("[RAW RESPONSE]", flush=True)
    print(response, flush=True)
    print("=" * 60, flush=True)

    return response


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
    return (
        "其他" in name or "其它" in name or bool(re.search(r"\bothers?\b", name, re.I))
    )


def parse_response(response: str, a_name: str = "", b_name: str = "") -> Dict:
    """
    解析模型输出：
      映射：有/无
      置信度：0-100（对我这个判断的确定程度）
    剪枝规则：映射=无 且 置信度 >= 阈值 → 剪枝
    另有两条名称兜底，优先于模型输出。
    """
    res = {
        "has_mapping": True,
        "confidence": 0,
        "reason": "",
        "parsed_ok": False,
        "should_keep": True,
    }

    if not response:
        res["reason"] = "[空输出，保守保留]"
        return res

    text = response.replace("*", "").replace("“", "").replace("”", "")
    text = text.replace(":", "：").strip()

    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("映射："):
            ans = line.replace("映射：", "").strip()
            res["parsed_ok"] = ans in ("有", "无")
            res["has_mapping"] = ans != "无"
        elif line.startswith("置信度："):
            m = re.fullmatch(r"置信度：\s*(\d{1,3})\s*%?", line)
            if m:
                res["confidence"] = int(m.group(1))
        elif line.startswith("理由："):
            res["reason"] = line.replace("理由：", "").strip()

    # 解析失败：保守保留
    if (
        not res["parsed_ok"]
        or not 0 <= res["confidence"] <= 100
        or not res["confidence"]
    ):
        res["parsed_ok"] = False
        res["reason"] = "[解析失败，保守保留] " + response[:100]
        return res

    # ---------- 兜底1：名称相同 / 高度相似 ----------
    if _is_same_or_similar(a_name, b_name):
        res["should_keep"] = True
        res["has_mapping"] = True
        res["reason"] = "[规则1兜底:名称相同/相似] " + res["reason"]
        return res

    # ---------- 兜底2：含"其他"/"其它"或独立英文词 other/others ----------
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
