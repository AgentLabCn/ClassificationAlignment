# python
import argparse
import json
import os
import meter
import re
import sys
import time
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Tuple, Set

Food_JSON_PATH = "data/GPC.json"
GB_JSON_PATH = "data/GB.json"
OUTPUT_CSV = "Food_GB_Qwen_coarse-grained_results.csv"
LOG_FILE = "run.log"
PARSE_FAIL_CSV = "parse_fail_records.csv"
OUTPUT_DIR_PER_GPC = "per_gpc_outputs"

PRUNE_RESULT_JSON = "roots_used.json"


START_GPC_INDEX = 1
FORCE_RESTART = True  # 仅重建派生 CSV，已完成批次从 coarse.sqlite 恢复
TEST_MODE = False
# ===================================================


def init_inference_runtime():
    """只在正式推理时加载依赖。--check-only 只需 Python 标准库。"""
    global pd, torch, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LLM_CONFIG
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    LLM_CONFIG = {
        "model_path": "models/Qwen3-8B",
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "temperature": 0.0,
        "max_new_tokens": 4096,
        "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        "repetition_penalty": 1.05,
    }


RUN_CONFIG = {
    "sleep_sec": 0.02,
    "save_temp_every_gpc": 10,
    "print_raw_output_chars": 400,
    "retry_times_on_parse_fail": 2,
    "gb_batch_size": 50,
    "min_ok_ratio_to_accept": 1.0,
    "per_gpc_output": True,
    "per_gpc_save_full_judgments": False,
}
# =================================================

llm_model = None
llm_tokenizer = None

# ===== 新增：LLM 调用统计 =====
_LLM_CALL_COUNT = 0       # LLM 调用次数
_LLM_TOTAL_TIME = 0.0     # LLM 累计耗时（秒）
_PROGRAM_START = 0.0      # 程序启动墙钟时间
# ==============================

_ALLOWED_RELATIONS = ("等价", "包含", "被包含", "无")
_PAIRED_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)
_PAIRED_ANALYSIS_RE = re.compile(r"<analysis>[\s\S]*?</analysis>", flags=re.IGNORECASE)
_ANY_THINK_TAG_RE = re.compile(r"</?think[^>]*>", flags=re.IGNORECASE)
_ANY_ANALYSIS_TAG_RE = re.compile(r"</?analysis[^>]*>", flags=re.IGNORECASE)

_IDX_LINE_RE = re.compile(
    r"(?mi)^\s*IDX\s*=\s*(\d+)\s*[\t ]+\s*(是|否)\s*[|｜]\s*(等价|包含|被包含|无)\s*[|｜]\s*([^\r\n]+?)\s*$"
)


def init_paths() -> None:
    global OUTPUT_CSV, LOG_FILE, PARSE_FAIL_CSV, OUTPUT_DIR_PER_GPC, TEMP_CSV
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base_dir = os.getcwd()
    OUTPUT_CSV = os.path.join(base_dir, os.path.basename(OUTPUT_CSV))
    LOG_FILE = os.path.join(base_dir, os.path.basename(LOG_FILE))
    PARSE_FAIL_CSV = os.path.join(base_dir, os.path.basename(PARSE_FAIL_CSV))
    OUTPUT_DIR_PER_GPC = os.path.join(base_dir, os.path.basename(OUTPUT_DIR_PER_GPC))
    TEMP_CSV = OUTPUT_CSV.replace(".csv", "_temp.csv")
    os.makedirs(OUTPUT_DIR_PER_GPC, exist_ok=True)
    try:
        with open(LOG_FILE, "a+", encoding="utf-8") as f:
            f.write(f"===== 程序初始化：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    except Exception:
        pass


def log_print(msg: str) -> None:
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_msg = f"[{current_time}] {msg}"
    print(log_msg, flush=True)
    try:
        with open(LOG_FILE, "a+", encoding="utf-8") as f:
            f.write(log_msg + "\n")
            f.flush()
    except Exception:
        pass


def _short(s: str, n: int) -> str:
    s2 = (s or "").replace("\r", "").replace("\n", "\\n")
    return s2[:n] + ("..." if len(s2) > n else "")


def strip_think_blocks(text: str) -> str:
    t = text or ""
    t = re.sub(_PAIRED_THINK_RE, "", t)
    t = re.sub(_PAIRED_ANALYSIS_RE, "", t)
    t = re.sub(_ANY_THINK_TAG_RE, "", t)
    t = re.sub(_ANY_ANALYSIS_TAG_RE, "", t)
    return (t or "").strip()


def safe_filename(s: str, max_len: int = 80) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff _\-.()]+", "_", s)
    s = s.strip(" ._")
    if not s:
        return "unnamed"
    return s[:max_len]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_nodes(path: str, report=log_print) -> List[Dict[str, Any]]:
    report(f"开始加载数据：{path}")
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"{path} 的顶层应为节点列表")
    res = []
    for x in raw:
        if not isinstance(x, dict):
            raise ValueError(f"{path} 第 {len(res)+1} 个节点不是 JSON 对象")
        if not x.get("desc"):
            x["desc"] = x.get("description") or "无"
        res.append(x)
    report(f"✅ 加载完成：{len(res)}个节点")
    return res


def build_root_map(nodes: List[Dict], system: str = "分类树") -> Dict[str, str]:
    """只在一个体系内，用 id → parent_id 链确定每个节点的根。"""
    parents = {}
    for node in nodes:
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id.strip() or node_id != node_id.strip():
            raise ValueError(f"{system} 节点 ID 为空或格式异常：{node_id!r}")
        if node_id in parents:
            raise ValueError(f"{system} 内部节点 ID 重复：{node_id}")
        if "parent_id" not in node:
            raise ValueError(f"{system} 节点 {node_id} 缺少 parent_id，根节点应为 null")
        parents[node_id] = node["parent_id"]

    root_ids = {}
    for start in parents:
        current = start
        chain = []
        seen = set()
        while current not in root_ids:
            if current in seen:
                raise ValueError(f"{system} 父链存在环：{chain} → {current}")
            seen.add(current)
            chain.append(current)
            parent = parents[current]
            if parent is None:
                root_ids[current] = current
                break
            if not isinstance(parent, str) or parent not in parents:
                raise ValueError(f"{system} 节点 {current} 的父节点不存在：{parent!r}")
            current = parent
        for node_id in chain:
            root_ids[node_id] = root_ids[current]
    return root_ids


def prepare_candidates(gpc_nodes: List[Dict], gb_nodes: List[Dict], prune_path: str,
                       report=print) -> Dict[str, List[Dict]]:
    """核对完整根对表，按 GPC 根 ID 缓存有序 GB 候选，供自检和正式推理共用。"""
    gpc_map = build_root_map(gpc_nodes, "GPC")
    gb_map = build_root_map(gb_nodes, "GB")
    gpc_sizes = Counter(gpc_map.values())
    gb_sizes = Counter(gb_map.values())
    if not gpc_sizes or not gb_sizes:
        raise ValueError("GPC 或 GB 分类树为空")
    for nodes, mapping in ((gpc_nodes, gpc_map), (gb_nodes, gb_map)):
        for node in nodes:
            node["root_id"] = mapping[node["id"]]

    with open(prune_path, encoding="utf-8-sig") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise ValueError("剪枝文件应为根节点对列表")
    seen, kept = set(), set()
    expected = 0
    for i, row in enumerate(records, 1):
        a, b = row["a_id"], row["b_id"]
        if a not in gpc_sizes or b not in gb_sizes:
            raise ValueError(f"剪枝第 {i} 条不属于本次 GPC/GB 根节点：{a}, {b}")
        if (a, b) in seen:
            raise ValueError(f"剪枝根节点对重复：{a}, {b}")
        seen.add((a, b))
        keep = row["should_keep"]
        if not isinstance(keep, bool):
            raise ValueError(f"剪枝第 {i} 条 should_keep 必须为 true 或 false")
        # 与剪枝脚本分别在两棵树中计算的子树大小核对，含根节点自身。
        product = gpc_sizes[a] * gb_sizes[b]
        for field, value in (("a_total_nodes", gpc_sizes[a]), ("b_total_nodes", gb_sizes[b]),
                             ("cut_pairs", 0 if keep else product)):
            if field in row and row[field] != value:
                raise ValueError(f"根对 {a}, {b} 的 {field} 为 {row[field]}，应为 {value}")
        if keep:
            kept.add((a, b))
            expected += product

    missing = {(a, b) for a in gpc_sizes for b in gb_sizes} - seen
    if missing:
        raise ValueError(f"剪枝表缺少 {len(missing)} 个根节点对，例如 {sorted(missing)[:3]}")
    # 保持原始 GB 顺序，避免改变其余 GPC 的分批及提示词。
    candidates = {
        a: [node for node in gb_nodes if (a, node["root_id"]) in kept]
        for a in gpc_sizes
    }
    actual = sum(len(candidates[node["root_id"]]) for node in gpc_nodes)
    if actual != expected:
        raise ValueError(f"候选计数不一致：按子树应有 {expected} 对，实际枚举 {actual} 对")
    empty = sum(not candidates[node["root_id"]] for node in gpc_nodes)
    report(f"剪枝文件：{prune_path}")
    report(f"根节点对：{len(gpc_sizes)} × {len(gb_sizes)} = {len(seen)}，保留 {len(kept)}")
    report(f"全量应保留 {expected:,} 对，粗筛枚举 {actual:,} 对，无候选 GPC 节点 {empty} 个")
    for node in gpc_nodes:
        if node["id"] == node["root_id"]:
            count = len(candidates[node["id"]])
            report(f"GPC 根 {node['id']} {node.get('name', '')}："
                   f"本树 {gpc_sizes[node['id']]} 个节点，每个节点匹配 {count} 个 GB")
    return candidates


def load_llm_model() -> None:
    global llm_model, llm_tokenizer
    if "LLM_CONFIG" not in globals():
        init_inference_runtime()
    if llm_model is not None and llm_tokenizer is not None:
        return
    model_path = LLM_CONFIG["model_path"]
    log_print(f"开始加载LLM模型：{model_path}")
    if not os.path.exists(model_path):
        log_print(f"❌ 模型文件不存在：{model_path}")
        sys.exit(1)
    try:
        llm_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if llm_tokenizer.pad_token_id is None:
            llm_tokenizer.pad_token_id = llm_tokenizer.eos_token_id
        llm_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=LLM_CONFIG["torch_dtype"],
            device_map=None,
        )
        llm_model.generation_config = GenerationConfig(
            temperature=float(LLM_CONFIG["temperature"]),
            do_sample=False,
            repetition_penalty=float(LLM_CONFIG["repetition_penalty"]),
            max_new_tokens=int(LLM_CONFIG["max_new_tokens"]),
        )
        device = LLM_CONFIG["device"]
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            llm_model.to(device)
        llm_model.eval()
        log_print("✅ 模型加载完成")
    except Exception as e:
        log_print(f"❌ 加载模型失败：{str(e)}")
        sys.exit(1)


def build_batch_prompt_text_lines(gpc: Dict[str, Any], gb_batch: List[Dict[str, Any]]) -> str:
    gpc_name = gpc.get("name", "无")
    gpc_path = gpc.get("path", "无")
    gpc_desc = gpc.get("desc", "无")
    expected_n = len(gb_batch)

    examples = (
        "示例（判断具体关系）：\n"
        "IDX=1\t是｜等价｜名称与描述均指向同一品类\n"
        "IDX=2\t是｜包含｜GB明显属于GPC的一个子类（如：巴氏杀菌乳是乳制品的子类）\n"
        "IDX=3\t是｜被包含｜GPC明显属于GB的一个子类（如：羊乳是生乳的子类）\n"
        "IDX=4\t否｜无｜两者明显不相关，没有上下位关系\n"
    )

    header = (
        "你是食品分类关系判定器，输出结构化行。\n"
        f"只能输出 {expected_n} 行，格式：IDX=i\\t是｜(等价/包含/被包含)｜理由 或 IDX=i\\t否｜无｜理由。\n"
        "\n"
        "【核心定义】\n"
        "- 等价：GPC和GB本质上是同一个品类（名称/描述指向同一概念，例如“灭菌乳”与“UHT灭菌乳”）。\n"
        "- 包含：GB是GPC的一个**具体子类**（即GB属于GPC的范畴，但GPC更广义，例如“巴氏杀菌乳”属于“乳与乳制品”）。\n"
        "- 被包含：GPC是GB的一个**具体子类**（即GPC属于GB的范畴，但GB更广义，例如“羊乳”属于“生乳”）。\n"
        "- 无：两者既不等价，也不存在任何上下位从属关系（例如“冰淇淋”与“火腿肠”）。\n"
        "\n"
        "【判断规则（强调召回）】\n"
        "1. 优先从**业务常识**判断：如果GB是GPC的一种常见细分品类，或GPC是GB的一种常见细分品类，都应标记为“是”（包含/被包含）。\n"
        "2. 不要仅因名称不完全一致或属于不同分类体系就判定为“无”，重点关注语义和行业惯例。\n"
        "3. 如果名称或描述中出现了明显的“包括”、“如”、“等”字样，通常说明存在上下位关系。\n"
        "4. 路径仅作为辅助参考（层级越深越可能为子类），但不同体系的路径不能直接比较。\n"
        "5. 若确实无法找到任何上下位关联，才判为“无”。\n"
        "\n"
        "【理由要求】一句话说明依据，简洁清晰（10字左右）。\n"
        + examples
        + f"\nGPC：{gpc_name} | 路径：{gpc_path} | 描述：{gpc_desc}\nGB列表：\n"
    )

    gb_lines = []
    for idx, gb in enumerate(gb_batch, start=1):
        gb_lines.append(
            f"IDX={idx}\t名称：{gb.get('name','无')} | 路径：{gb.get('path','无')} | 描述：{gb.get('desc','无')}"
        )
    return header + "\n".join(gb_lines) + "\n"


def build_chat_input(prompt_content: str):
    if hasattr(llm_tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": "你是一个只输出结构化结果行的分类判定器。禁止输出思考过程。"},
            {"role": "user", "content": prompt_content},
        ]
        prompt = llm_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return llm_tokenizer(prompt, return_tensors="pt")
    return llm_tokenizer(prompt_content, return_tensors="pt")


def _do_generate(one_prompt_content: str) -> str:
    global _LLM_CALL_COUNT, _LLM_TOTAL_TIME

    _t0 = time.time()   # ← 新增：开始计时

    inputs = build_chat_input(one_prompt_content)
    device = LLM_CONFIG["device"]
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        inputs = {k: v.to(device) for k, v in inputs.items()}
    do_sample = False
    gen_kwargs: Dict[str, Any] = dict(
        **inputs,
        max_new_tokens=int(LLM_CONFIG["max_new_tokens"]),
        do_sample=do_sample,
        repetition_penalty=float(LLM_CONFIG["repetition_penalty"]),
        eos_token_id=llm_tokenizer.eos_token_id,
        pad_token_id=llm_tokenizer.pad_token_id,
        use_cache=True,
        return_dict_in_generate=False,
        output_scores=False,
    )
    if do_sample:
        gen_kwargs["temperature"] = float(LLM_CONFIG["temperature"])
    with torch.no_grad():
        meter.call()
        outputs = llm_model.generate(**gen_kwargs)
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = outputs[0][prompt_len:]
    resp = llm_tokenizer.decode(gen_ids, skip_special_tokens=False)
    try:
        del outputs, gen_ids, inputs
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ===== 新增：累计调用次数和耗时 =====
    _LLM_CALL_COUNT += 1
    _LLM_TOTAL_TIME += (time.time() - _t0)

    return (resp or "").strip()


def _enforce_text_lines_prompt(base_prompt_content: str, expected_n: int) -> str:
    return (
        base_prompt_content
        + "\n现在必须且只能输出 "
        + str(expected_n)
        + " 行，每行严格格式化。\n"
    )


def parse_idx_lines(raw_resp: str, expected_n: int) -> Tuple[List[Tuple[str, str, str]], int]:
    cleaned = strip_think_blocks(raw_resp or "")
    found: Dict[int, Tuple[str, str, str]] = {}
    for m in _IDX_LINE_RE.finditer(cleaned):
        try:
            idx = int(m.group(1))
        except Exception:
            continue
        decision = (m.group(2) or "").strip()
        relation = (m.group(3) or "").strip()
        reason = (m.group(4) or "").strip()
        if idx < 1 or idx > expected_n:
            continue
        if relation not in _ALLOWED_RELATIONS:
            continue
        if decision not in ("是", "否"):
            continue
        if relation in ("等价", "包含", "被包含") and decision != "是":
            continue
        if relation == "无" and decision != "否":
            continue
        if not reason:
            continue
        found[idx] = (decision, relation, reason)
    out: List[Tuple[str, str, str]] = []
    ok_cnt = 0
    for i in range(1, expected_n + 1):
        if i in found:
            out.append(found[i])
            ok_cnt += 1
        else:
            out.append(("否", "无", "解析失败：缺失IDX行"))
    return out, ok_cnt


def chunk_list(xs: List[Dict[str, Any]], n: int) -> List[List[Dict[str, Any]]]:
    if n <= 0:
        return [xs]
    return [xs[i : i + n] for i in range(0, len(xs), n)]


def load_pairs_from_csv(path: str) -> Set[Tuple[str, str]]:
    processed: Set[Tuple[str, str]] = set()
    if not os.path.exists(path):
        return processed
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
    if "gpc_id" not in df.columns or "gb_id" not in df.columns:
        raise ValueError(f"续跑文件 {path} 缺少 gpc_id 或 gb_id，不能按名称或列序号续跑")
    processed = set(zip(df["gpc_id"], df["gb_id"]))
    if len(processed) != len(df):
        raise ValueError(f"续跑文件 {path} 有重复 ID 对，请核对后再运行")
    log_print(f"已从 `{path}` 加载已处理对：{len(processed)} 条")
    return processed


def append_csv_row(rec: Dict[str, Any], out_path: str) -> None:
    header = not os.path.exists(out_path)
    try:
        import csv
        with open(out_path,"a",encoding="utf-8-sig" if header else "utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rec))
            if header: w.writeheader()
            w.writerow(rec)
    except Exception as e:
        raise RuntimeError(f"写入失败 {out_path}") from e


def append_parse_fail_rows(rows: List[Dict[str, Any]], out_path: str) -> None:
    if not rows:
        return
    header = not os.path.exists(out_path)
    try:
        pd.DataFrame(rows).to_csv(out_path, mode="a", index=False, header=header, encoding="utf-8-sig")
    except Exception as e:
        log_print(f"❌ 追加写入解析失败表 `{out_path}` 失败：{e}")


def process_single_gpc(
    gpc: Dict[str, Any],
    gb_nodes: List[Dict[str, Any]],
    is_first_gpc: bool,
    gpc_seq: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    log_print(f"开始处理 GPC #{gpc_seq}：{gpc.get('name','')}（GB总数：{len(gb_nodes)}）")
    all_candidates: List[Dict[str, Any]] = []
    first_gpc_all_judgments: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    parse_fail_records: List[Dict[str, Any]] = []

    gb_batches = chunk_list(gb_nodes, int(RUN_CONFIG["gb_batch_size"]))
    for b_idx, gb_batch in enumerate(gb_batches, start=1):
        batch_key = (gpc["id"], *(item["id"] for item in gb_batch))
        cached_rows = meter.fetch(batch_key)
        if cached_rows is not None:
            all_rows.extend(cached_rows)
            all_candidates.extend(r for r in cached_rows if r["decision"]=="是")
            continue
        expected_n = len(gb_batch)
        base_prompt = build_batch_prompt_text_lines(gpc, gb_batch)
        prompt = _enforce_text_lines_prompt(base_prompt, expected_n)

        max_retries = int(RUN_CONFIG.get("retry_times_on_parse_fail", 2))
        raw_resp = ""
        parsed = None
        ok_cnt = 0
        retry_used = 0
        final_failed = False

        for attempt in range(max_retries + 1):
            try:
                if attempt == 0:
                    raw_resp = _do_generate(prompt)
                else:
                    retry_prompt = (
                        prompt
                        + f"\n【重试强约束】上次输出未完全符合格式，现在必须严格输出恰好 {expected_n} 行，每行格式为：IDX=i\t是｜(关系)｜理由 或 IDX=i\t否｜无｜理由。禁止添加任何额外文字，直接输出行。\n"
                    )
                    raw_resp = _do_generate(retry_prompt)
                    log_print(f"🔄 GPC #{gpc_seq} 批 {b_idx} 重试 {attempt}/{max_retries}")
                    retry_used = attempt

                parsed, ok_cnt = parse_idx_lines(raw_resp, expected_n)
                if ok_cnt == expected_n:
                    break
                else:
                    log_print(f"⚠️ GPC #{gpc_seq} 批 {b_idx} 解析不完整（{ok_cnt}/{expected_n} 行成功），尝试 {attempt+1}/{max_retries+1}")
                    parsed = None
            except Exception as e:
                meter.retry_error(e, batch_key, attempt, max_retries)
                log_print(f"❌ 生成/解析异常（GPC #{gpc_seq} 批 {b_idx} 尝试 {attempt}）：{e}")
                parsed = None

        if parsed is None or ok_cnt != expected_n:
            final_failed = True
            log_print(f"❌❌ GPC #{gpc_seq} 批 {b_idx} 经过 {max_retries} 次重试后仍然解析失败！将使用默认填充（{expected_n} 行全部标记为失败）")
            parsed = [("", "", f"解析失败：缺失IDX行（重试{max_retries}次后失败）") for _ in range(expected_n)]
            ok_cnt = 0
        else:
            log_print(f"✅ GPC #{gpc_seq} 批 {b_idx} 解析成功（{ok_cnt}/{expected_n} 行）")

        for i, (decision, relation, reason) in enumerate(parsed, start=1):
            gb = gb_batch[i - 1]
            rec = {
                "parse_fail": final_failed,
                "gpc_seq": gpc_seq,
                "gpc_id": str(gpc.get("id", "") or ""),
                "gpc_name": gpc.get("name", ""),
                "gb_id": str(gb.get("id", "") or ""),
                "gb_name": gb.get("name", ""),
                "decision": decision,
                "relation": relation,
                "reason": reason,
                "raw_output": _short(raw_resp, int(RUN_CONFIG.get("print_raw_output_chars", 400))),
                "batch_idx": b_idx,
                "retry_used": retry_used if not final_failed else max_retries,
            }
            all_rows.append(rec)
            if decision == "是" and relation in ("等价", "包含", "被包含"):
                all_candidates.append(rec)
            if "解析失败" in reason:
                parse_fail_records.append(rec)

        if parsed is not None and len(parsed) == expected_n:
            log_print(f"📋 GPC #{gpc_seq} 批 {b_idx} 明细（共{expected_n}条）:")
            for idx_in_batch, (decision, relation, reason) in enumerate(parsed, start=1):
                gb = gb_batch[idx_in_batch - 1]
                gb_name = gb.get("name", "未知")
                log_print(f"  IDX={idx_in_batch}: GB={gb_name} | {decision}｜{relation}｜{reason}")
        else:
            log_print(f"⚠️ 无法打印明细，parsed 长度异常：{len(parsed) if parsed else 0}")

        if not final_failed and parsed is not None:
            meter.store(batch_key,all_rows[-expected_n:])
            yes_count = sum(1 for d, r, _ in parsed if d == "是")
            no_count = expected_n - yes_count
            rel_counts = {}
            for _, r, _ in parsed:
                rel_counts[r] = rel_counts.get(r, 0) + 1
            rel_str = ", ".join(f"{k}:{v}" for k, v in rel_counts.items())
            log_print(f"📊 GPC #{gpc_seq} 批 {b_idx}（共{expected_n}条）: 判定 是={yes_count}, 否={no_count} | 关系分布: {rel_str}")
        else:
            log_print(f"📊 GPC #{gpc_seq} 批 {b_idx}（共{expected_n}条）: 整批解析失败，未判定")

        time.sleep(float(RUN_CONFIG.get("sleep_sec", 0.02)))

    if is_first_gpc:
        first_gpc_all_judgments = list(all_rows)
    return all_candidates, first_gpc_all_judgments, all_rows, parse_fail_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="M1 粗筛，按体系内父节点 ID 确定根")
    parser.add_argument("--gpc", default=Food_JSON_PATH)
    parser.add_argument("--gb", default=GB_JSON_PATH)
    parser.add_argument("--prune", default=PRUNE_RESULT_JSON)
    parser.add_argument("--check-only", action="store_true", help="仅枚举全量候选，不加载模型或写入文件")
    args = parser.parse_args()
    # 始终用完整树校验父链，再执行原来的测试切片。
    diagnostics = []
    try:
        gpc_nodes = load_nodes(args.gpc, diagnostics.append)
        gb_nodes = load_nodes(args.gb, diagnostics.append)
        gb_by_gpc_root = prepare_candidates(gpc_nodes, gb_nodes, args.prune, diagnostics.append)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"候选校验失败：{exc}")
    if args.check_only:
        print("\n".join(diagnostics))
        sys.exit(0)
    if not any(gb_by_gpc_root.values()):
        sys.exit("剪枝结果未保留任何根节点对，粗筛输入为 0 对，停止推理。")

    init_inference_runtime()
    _PROGRAM_START = time.time()
    init_paths()

    if TEST_MODE:
        OUTPUT_CSV = OUTPUT_CSV.replace(".csv", "_test5x200.csv")
        TEMP_CSV = TEMP_CSV.replace(".csv", "_test5x200.csv")
        LOG_FILE = LOG_FILE.replace(".log", "_test5x200.log")
        PARSE_FAIL_CSV = PARSE_FAIL_CSV.replace(".csv", "_test5x200.csv")
        if FORCE_RESTART:
            for f in [TEMP_CSV, OUTPUT_CSV, PARSE_FAIL_CSV]:
                if os.path.exists(f):
                    os.remove(f)
                    log_print(f"🗑️ 已删除旧文件：{f}")
        try:
            with open(LOG_FILE, "w", encoding="utf-8") as f:
                f.write(f"===== 🧪 TEST MODE 启动：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        except Exception:
            pass
        log_print("🧪🧪🧪 测试模式已启用：仅加载前5个GPC节点和前200个GB节点")
    else:
        try:
            with open(LOG_FILE, "w", encoding="utf-8") as f:
                f.write(f"===== 程序启动：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        except Exception:
            pass

    for message in diagnostics:
        log_print(message)

    if TEST_MODE:
        gpc_nodes = gpc_nodes[:5]
        gb_nodes = gb_nodes[:200]
        test_ids = {node["id"] for node in gb_nodes}
        gb_by_gpc_root = {
            root_id: [node for node in nodes if node["id"] in test_ids]
            for root_id, nodes in gb_by_gpc_root.items()
        }
        log_print(f"📊 实际 GPC 节点数：{len(gpc_nodes)}，GB 节点数：{len(gb_nodes)}，理论候选对：{len(gpc_nodes) * len(gb_nodes)}")

    # 续跑控制（因为 FORCE_RESTART=True，会强制删除临时文件）
    if FORCE_RESTART:
        log_print("从 SQLite 断点恢复，重建临时 CSV")
        if os.path.exists(TEMP_CSV):
            os.remove(TEMP_CSV)
            log_print(f"🗑️ 已删除旧临时文件：{TEMP_CSV}")
        processed_pairs = set()
    else:
        processed_pairs = load_pairs_from_csv(TEMP_CSV)
        if processed_pairs:
            valid_ids = {(g["id"], b["id"]) for g in gpc_nodes
                         for b in gb_by_gpc_root[g["root_id"]]}
            if not processed_pairs.issubset(valid_ids):
                raise ValueError("临时表包含当前剪枝范围外的 ID 对，请按阈值使用独立目录")
            log_print(f"🔄 续跑模式：已加载 {len(processed_pairs)} 个已处理对，将跳过它们")
        else:
            log_print("🔄 续跑模式：无历史记录，从头开始")

    load_llm_model()

    if bool(RUN_CONFIG.get("per_gpc_output", False)):
        ensure_dir(OUTPUT_DIR_PER_GPC)

    total_gpc = len(gpc_nodes)
    log_print(f"开始全局推理 → 共{total_gpc}个GPC节点（GB批大小：{RUN_CONFIG['gb_batch_size']}）")
    log_print(f"起始序号：{START_GPC_INDEX}（1-based），将跳过序号小于该值的 GPC")
    if not FORCE_RESTART:
        log_print(f"续跑信息：已加载 {len(processed_pairs)} 条已处理对（来自临时文件）")

    total_rows_written = 0
    total_candidates = 0
    is_first_gpc = True

    for idx, gpc in enumerate(gpc_nodes, start=1):
        if idx < START_GPC_INDEX:
            log_print(f"跳过（序号 {idx} < 起始序号 {START_GPC_INDEX}）：{gpc.get('name', '')}")
            continue

        log_print("\n====================================================")
        log_print(f"📈 全局进度：{idx}/{total_gpc}")
        log_print("====================================================")

        gpc_name = gpc.get("name", "")

        # 索引键只来自 GPC，列表中的节点只来自 GB。
        gpc_root = gpc["root_id"]
        filtered_gb = gb_by_gpc_root[gpc_root]
        if not filtered_gb:
            log_print(f"跳过（无有效 GB 配对）：{gpc_name}，ID={gpc['id']}，根ID={gpc_root}")
            continue
        log_print(f"GPC {gpc_name} 有效 GB 数：{len(filtered_gb)} / {len(gb_nodes)}")

        gpc_id = str(gpc.get("id", "") or "")
        done_cnt = sum((gpc_id, gb["id"]) in processed_pairs for gb in filtered_gb)
        if done_cnt >= len(filtered_gb):
            log_print(f"跳过（临时表已完成）：{idx} {gpc_name} （已对数 {done_cnt}）")
            if is_first_gpc:
                is_first_gpc = False
            continue

        gpc_candidates, first_judgments, gpc_all_rows, gpc_parse_fails = process_single_gpc(
            gpc, filtered_gb, is_first_gpc, idx
        )

        written_this_gpc = 0
        for rec in gpc_all_rows:
            key = (str(rec.get("gpc_id", "")), str(rec.get("gb_id", "")))
            if key in processed_pairs:
                continue
            try:
                append_csv_row(rec, TEMP_CSV)
            except Exception as e:
                raise RuntimeError(f"追加临时文件失败：{e}") from e
            processed_pairs.add(key)
            written_this_gpc += 1
            total_rows_written += 1

        append_parse_fail_rows(gpc_parse_fails, PARSE_FAIL_CSV)

        if bool(RUN_CONFIG.get("per_gpc_output", False)):
            try:
                gpc_name_safe = safe_filename(str(gpc.get("name", "")))
                gpc_id_safe = safe_filename(str(gpc.get("id", "")))
                out_path = os.path.join(OUTPUT_DIR_PER_GPC, f"{idx:04d}_{gpc_id_safe}_{gpc_name_safe}_candidates.csv")
                pd.DataFrame(gpc_candidates).to_csv(out_path, index=False, encoding="utf-8-sig")
                log_print(f"💾 已保存单GPC候选对：{out_path}（{len(gpc_candidates)}条）")
                if bool(RUN_CONFIG.get("per_gpc_save_full_judgments", False)):
                    all_judg_path = os.path.join(OUTPUT_DIR_PER_GPC, f"{idx:04d}_{gpc_id_safe}_{gpc_name_safe}_full_judgments.csv")
                    pd.DataFrame(gpc_all_rows).to_csv(all_judg_path, index=False, encoding="utf-8-sig")
                    log_print(f"💾 已保存单GPC全量判断：{all_judg_path}")
            except Exception as e:
                log_print(f"⚠️ 保存单GPC文件失败：{str(e)}")

        total_candidates += len(gpc_candidates)

        if (idx) % int(RUN_CONFIG["save_temp_every_gpc"]) == 0:
            try:
                log_print(f"已写入 {total_rows_written} 行")
            except Exception as e:
                log_print(f"⚠️ 周期性临时保存失败：{str(e)}")

        if is_first_gpc and first_judgments:
            try:
                first_gpc_df = pd.DataFrame(first_judgments)
                first_gpc_csv = "first_gpc_full_judgment.csv"
                first_gpc_df.to_csv(first_gpc_csv, index=False, encoding="utf-8-sig")
                log_print(f"📝 第一个GPC（{gpc.get('name','')}）的所有判断结果已保存到：{first_gpc_csv}")
            except Exception as e:
                log_print(f"⚠️ 保存第一个GPC完整判断失败：{str(e)}")
            is_first_gpc = False

    try:
        if os.path.exists(TEMP_CSV):
            df = pd.read_csv(TEMP_CSV, encoding="utf-8-sig", dtype=str, low_memory=False)
            df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
            log_print(f"💾 全局结果CSV已保存：{OUTPUT_CSV}（共{len(df)}行）")
        else:
            log_print(f"⚠️ 未检测到临时文件：{TEMP_CSV}，未生成最终文件")
    except Exception as e:
        log_print(f"❌ 最终保存失败：{str(e)}")

    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    # ===== 新增：LLM 调用统计 =====
    total_wall = time.time() - _PROGRAM_START
    log_print("")
    log_print("=" * 60)
    log_print("📊 运行统计")
    log_print("=" * 60)
    log_print(f"程序总耗时        : {total_wall:.2f} 秒（{total_wall/60:.2f} 分钟）")
    log_print(f"LLM 调用次数      : {_LLM_CALL_COUNT}")
    log_print(f"LLM 总耗时        : {_LLM_TOTAL_TIME:.2f} 秒（{_LLM_TOTAL_TIME/60:.2f} 分钟）")
    if _LLM_CALL_COUNT > 0:
        avg = _LLM_TOTAL_TIME / _LLM_CALL_COUNT
        log_print(f"平均单次耗时      : {avg:.3f} 秒/次")
    else:
        log_print("平均单次耗时      : N/A（无调用）")
    log_print(f"写入临时表行数    : {total_rows_written}")
    log_print(f"候选对（是）总数  : {total_candidates}")
    log_print("=" * 60)

    log_print(f"===== 程序结束：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")
