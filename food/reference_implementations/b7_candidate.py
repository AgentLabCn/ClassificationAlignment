#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

# ===================== 配置区 =====================
# 新增：配对表格路径 + 列名
PAIRS_TABLE_PATH = "./experiment_inputs/精筛合并.xlsx"   # pair table: coarse-filter merge table, or the full enumeration produced by tools/enumerate_all_pairs.py
COL_GPC_NAME = "GPC分类体系类别名"
COL_GB_NAME  = "GB分类体系类别名"
COL_GPC_PATH = "GPC路径"
COL_GB_PATH  = "GB路径"
COL_GPC_DESC = "GPC描述"
COL_GB_DESC  = "GB描述"

OUTPUT_CSV = "单阶段精筛结果_全量.csv"
MISSING_CSV = "未找到的节点_全量.csv"
LOG_FILE = "single_stage_refine_full.log"
COST_STATS_JSON = "single_stage_refine_cost_stats.json"

TEST_LIMIT = None          # 例如 10 表示只处理前10对，None 表示全量

REFINE_LLM_CONFIG = {
    "model_path": "models/Qwen3-30B-A3B-Instruct-2507",
    "device": "cuda:2" if torch.cuda.is_available() else "cpu",
    "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
    "temperature": 0.2,
    "top_p": 0.9,
    "max_new_tokens": 1800,
    "repetition_penalty": 1.05,
}

RUN_CONFIG = {
    "sleep_sec": 0.02,
    "retry_times_on_parse_fail": 2,
    "print_raw_output_chars": 600,
    "save_every": 50,   # 每处理多少对保存一次，防止中断丢结果
}
# =================================================

# 全局模型变量
refine_model = None
refine_tokenizer = None

# ===== 新增：成本统计全局变量 =====
_LLM_CALL_COUNT = 0       # LLM 调用次数（含重试）
_LLM_TOTAL_TIME = 0.0     # LLM 累计耗时（秒）
_PROGRAM_START = 0.0      # 程序启动墙钟时间
# ==================================

_ALLOWED_RELATIONS = ("等价", "包含", "被包含", "无")

_PAIRED_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)
_PAIRED_ANALYSIS_RE = re.compile(r"<analysis>[\s\S]*?</analysis>", flags=re.IGNORECASE)
_ANY_THINK_TAG_RE = re.compile(r"</?think[^>]*>", flags=re.IGNORECASE)
_ANY_ANALYSIS_TAG_RE = re.compile(r"</?analysis[^>]*>", flags=re.IGNORECASE)
_FINAL_REL_RE = re.compile(
    r"(?mi)^\s*FINAL_RELATION\s*:\s*(等价|包含|被包含|无)\s*(?:<\|[^>]*\|>)?\s*$"
)
_FINAL_DEC_RE = re.compile(
    r"(?mi)^\s*FINAL_DECISION\s*:\s*(是|否)\s*(?:<\|[^>]*\|>)?\s*$"
)


def log_print(msg: str, to_stdout: bool = True) -> None:
    """日志：写文件 + 可选打印到 stdout（用 tqdm.write 避免打断进度条）"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_msg = f"[{current_time}] {msg}"
    if to_stdout:
        try:
            tqdm.write(log_msg)
        except Exception:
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


def _strip_special_tokens(t: str) -> str:
    return re.sub(r"<\|[^>]*\|>", "", t) if t else ""


# ===================== 从表格读取配对 =====================
def _safe_cell(v) -> str:
    """把单元格值安全地转成字符串，NaN -> ''"""
    if v is None:
        return ""
    if isinstance(v, float) and pd.isna(v):
        return ""
    s = str(v).strip()
    if s.lower() in ("nan", "none"):
        return ""
    return s


def load_pairs_from_table(
    filepath: str,
    col_gpc_name: str,
    col_gb_name: str,
    col_gpc_path: str,
    col_gb_path: str,
    col_gpc_desc: str,
    col_gb_desc: str,
) -> List[Dict[str, Any]]:
    """从Excel/CSV读取配对表格，返回 pairs 列表"""
    if not os.path.exists(filepath):
        log_print(f"❌ 配对表格不存在：{filepath}")
        sys.exit(1)

    if filepath.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(filepath)
    elif filepath.lower().endswith(".csv"):
        df = pd.read_csv(filepath, encoding="utf-8-sig")
    else:
        raise ValueError(f"不支持的表格格式：{filepath}")

    required = [col_gpc_name, col_gb_name, col_gpc_path, col_gb_path, col_gpc_desc, col_gb_desc]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise KeyError(f"表格缺少列：{missing_cols}，实际列为：{list(df.columns)}")

    pairs = []
    for _, row in df.iterrows():
        gpc_name = _safe_cell(row[col_gpc_name])
        gb_name  = _safe_cell(row[col_gb_name])
        gpc_path = _safe_cell(row[col_gpc_path])
        gb_path  = _safe_cell(row[col_gb_path])
        gpc_desc = _safe_cell(row[col_gpc_desc])
        gb_desc  = _safe_cell(row[col_gb_desc])

        if not gpc_name or not gb_name:
            continue

        gpc_node = {"id": "", "name": gpc_name, "path": gpc_path, "desc": gpc_desc}
        gb_node  = {"id": "", "name": gb_name,  "path": gb_path,  "desc": gb_desc}
        pairs.append({
            "gpc_name": gpc_name,
            "gb_name": gb_name,
            "gpc_node": gpc_node,
            "gb_node": gb_node,
        })
    log_print(f"✅ 从表格读取配对：{len(pairs)} 对（原始行数 {len(df)}）")
    return pairs
# ==========================================================


def load_refine_llm() -> None:
    global refine_model, refine_tokenizer
    if refine_model is not None and refine_tokenizer is not None:
        return
    model_path = REFINE_LLM_CONFIG["model_path"]
    log_print(f"开始加载精筛LLM模型：{model_path}")
    if not os.path.exists(model_path):
        log_print(f"❌ 模型文件不存在：{model_path}")
        sys.exit(1)
    try:
        refine_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if refine_tokenizer.pad_token_id is None:
            refine_tokenizer.pad_token_id = refine_tokenizer.eos_token_id
        refine_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=REFINE_LLM_CONFIG["torch_dtype"],
            device_map=None,
        )
        refine_model.generation_config = GenerationConfig(
            temperature=float(REFINE_LLM_CONFIG["temperature"]),
            do_sample=True,
            top_p=float(REFINE_LLM_CONFIG["top_p"]),
            repetition_penalty=float(REFINE_LLM_CONFIG["repetition_penalty"]),
            max_new_tokens=int(REFINE_LLM_CONFIG["max_new_tokens"]),
        )
        device = REFINE_LLM_CONFIG["device"]
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            refine_model.to(device)
        refine_model.eval()
        log_print("✅ 精筛模型加载完成")
    except Exception as e:
        log_print(f"❌ 加载精筛模型失败：{str(e)}")
        sys.exit(1)


def _build_chat_input(tokenizer, prompt_content: str):
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": "你是一个只输出结果且不输出思考过程的分类关系判定器。"},
            {"role": "user", "content": prompt_content},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tokenizer(prompt, return_tensors="pt")
    return tokenizer(prompt_content, return_tensors="pt")


def _refine_generate(prompt_content: str) -> str:
    global _LLM_CALL_COUNT, _LLM_TOTAL_TIME
    _t0 = time.time()   # ← 新增：开始计时

    inputs = _build_chat_input(refine_tokenizer, prompt_content)
    device = REFINE_LLM_CONFIG["device"]
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        inputs = {k: v.to(device) for k, v in inputs.items()}
    gen_kwargs = dict(
        **inputs,
        max_new_tokens=int(REFINE_LLM_CONFIG["max_new_tokens"]),
        do_sample=True,
        temperature=float(REFINE_LLM_CONFIG["temperature"]),
        top_p=float(REFINE_LLM_CONFIG["top_p"]),
        repetition_penalty=float(REFINE_LLM_CONFIG["repetition_penalty"]),
        eos_token_id=refine_tokenizer.eos_token_id,
        pad_token_id=refine_tokenizer.pad_token_id,
        use_cache=True,
        return_dict_in_generate=False,
        output_scores=False,
    )
    with torch.no_grad():
        outputs = refine_model.generate(**gen_kwargs)
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = outputs[0][prompt_len:]
    resp = refine_tokenizer.decode(gen_ids, skip_special_tokens=False)
    try:
        del outputs, gen_ids, inputs
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ===== 新增：累计调用次数和耗时 =====
    _LLM_CALL_COUNT += 1
    _LLM_TOTAL_TIME += (time.time() - _t0)
    # ====================================

    return (resp or "").strip()


def build_refine_prompt(gpc: Dict, gb: Dict) -> str:
    gpc_name = gpc.get("name", "") or ""
    gpc_path = gpc.get("path", "") or ""
    gpc_desc = gpc.get("desc", "") or ""
    gb_name = gb.get("name", "") or ""
    gb_path = gb.get("path", "") or ""
    gb_desc = gb.get("desc", "") or ""

    return (
        "你是分类关系判定器，核心任务是基于食品行业通用业务常识，判断 GPC 与 GB 两个食品类别之间的映射关系。\n"
        "\n"
        "【核心判定基调】\n"
        "这是业务场景的分类对齐工作，不是严谨的数学证明或法律条文抠字。禁止因非核心的文本细节差异、轻微的边界不确定性，就否定明确的品类关联，更不能以此为核心理由直接判定为「无」。\n"
        "\n"
        "任务：判断 GPC 与 GB 是否存在四种关系之一：等价/包含/被包含/无。\n"
        "判定含义（完全按此标准）：\n"
        "1) 等价：两者表示同一类食物类别，核心范围基本一致。\n"
        "2) 包含：GPC 表示的食品类目核心范围完全涵盖 GB 表示的食品类目（GPC ⊇ GB）。\n"
        "3) 被包含：GB 表示的食品类目核心范围完全涵盖 GPC 表示的食品类目（GPC ⊆ GB）。\n"
        "4) 无：两者核心品类完全不相关，无任何业务层面的有效交集。\n"
        "\n"
        "重要规则：你必须先判断“关系”属于上述四种之一，然后再输出“是/否”。\n"
        "关系为 等价/包含/被包含 时，FINAL_DECISION 必须为“是”。\n"
        "关系为 无 时，FINAL_DECISION 必须为“否”。\n"
        "\n"
        "【禁止滥用的判无理据】（仅当有明确证据证明核心范围完全错位时，才可判定为「无」；以下情况禁止作为判无的核心理由）\n"
        "1.  通用格式套话：GB/GPC描述中「13.0特殊膳食用食品涉及品种除外」「不适用于特殊膳食用食品」「参照相关标准执行」「除国家另有规定外」等全行业通用的合规性套话，一律视为格式性内容，不得以此判定范围不确定、进而判无。\n"
        "2.  同义文字差异：完全忽略「与」「及」「和」「及其」的文字区别，视为完全同义；忽略标点符号、换行等不影响核心含义的格式差异，不得以此判无。\n"
        "3.  括号内容的区分处理规则：\n"
        "   - 若括号内为**辅助性举例、场景补充、同义解释**（仅为帮助理解，不改变前面核心品类的定义和范围），必须直接忽略，不得以此判定范围不一致、进而判无。\n"
        "     典型示例：「其他乳制品(如乳清粉、酪蛋白粉等)」「调制炼乳(包括加糖炼乳等)」\n"
        "   - 若括号内为**核心范围的排他性限定**（明确排除了该品类的核心子类，直接改变了前面品类的核心边界），才可纳入范围判断。\n"
        "     典型示例：「发酵乳（不含风味发酵乳）」「乳制品（不含婴幼儿配方乳粉）」\n"
        "   - 兜底规则：若无法明确判断括号内容是辅助举例还是核心限定，默认按辅助举例处理，不得以此为核心理由判无。\n"
        "4.  分类层级与路径差异：完全忽略品类在各自体系中的层级、父类路径的表述差异，仅判断末端品类的核心业务含义，不得以此判定边界不确定、进而判无。\n"
        "5.  描述详略差异：不得因一方有详细描述、另一方无描述/描述简略，就判定边界不确定、进而判无。核心品类名称一致时，默认采用食品行业通用标准定义。\n"
        "6.  轻微边界不确定性：若你已分析出两者存在明确的业务关联、核心范围有高度重合，哪怕无法100%精准确定边界细节，也必须按行业常识选择最贴合的等价/包含/被包含，绝对不能以此为核心理由判无。\n"
        "\n"
        "【判断优先级指引】\n"
        "1.  仅当两者核心品类完全不相关、无任何业务层面的有效交集时，才能判定为「无」。\n"
        "2.  若核心品类名称高度一致、核心业务范围基本重合，优先判定为「等价」；若存在明确的上下位从属关系，判定为「包含/被包含」。\n"
        "3.  兜底要求：只要能确定两者存在明确的业务关联，禁止判定为「无」。\n"
        "\n"
        "要求：\n"
        "A）允许输出长解释。\n"
        "C）不要输出 /<analysis>。\n"
        "D）最后必须以【两行结构化结论】收尾，且严格匹配以下格式（两行顺序可互换）：\n"
        "FINAL_DECISION: 是/否\n"
        "FINAL_RELATION: 等价/包含/被包含/无\n"
        "\n"
        f"GPC：\n- 名称：{gpc_name}\n- 路径：{gpc_path}\n- 描述：{gpc_desc}\n"
        f"\nGB：\n- 名称：{gb_name}\n- 路径：{gb_path}\n- 描述：{gb_desc}\n"
        "\n"
    )


@dataclass
class RefineResult:
    decision: str
    relation: str
    explanation: str
    raw_output: str


def parse_refine_output(raw_resp: str) -> Optional[RefineResult]:
    cleaned = strip_think_blocks(raw_resp or "")
    cleaned = _strip_special_tokens(cleaned)
    m_rel = None
    m_dec = None
    for m in _FINAL_REL_RE.finditer(cleaned):
        m_rel = m
    for m in _FINAL_DEC_RE.finditer(cleaned):
        m_dec = m
    if not m_rel or not m_dec:
        return None
    relation = (m_rel.group(1) or "").strip()
    decision = (m_dec.group(1) or "").strip()
    if relation not in _ALLOWED_RELATIONS or decision not in ("是", "否"):
        return None
    if (relation == "无" and decision != "否") or (relation != "无" and decision != "是"):
        return None
    cut_pos = cleaned.lower().rfind("final_decision")
    if cut_pos < 0:
        cut_pos = cleaned.lower().rfind("final_relation")
    explanation = cleaned[:cut_pos].strip() if cut_pos >= 0 else cleaned.strip()
    return RefineResult(decision=decision, relation=relation, explanation=explanation, raw_output=raw_resp or "")


def enforce_retry_prompt(base_prompt: str) -> str:
    return base_prompt + "\n【重试强约束】\n你必须丢弃之前输出。\n请在最后严格输出两行（两行顺序可互换）：\nFINAL_DECISION: 是/否\nFINAL_RELATION: 等价/包含/被包含/无\n并确保两行可被程序解析。\n"


def save_results_csv(results: List[Dict[str, Any]], out_path: str) -> None:
    try:
        out_df = pd.DataFrame(results)
        out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    except Exception as e:
        log_print(f"❌ 保存结果到 {out_path} 失败：{e}", to_stdout=False)


def main() -> None:
    global _PROGRAM_START
    _PROGRAM_START = time.time()

    # ===== 重置 GPU 峰值显存统计 =====
    device = REFINE_LLM_CONFIG["device"]
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        try:
            torch.cuda.reset_peak_memory_stats(device=device)
        except Exception:
            pass
    # ==================================

    try:
        with open(LOG_FILE, "a+", encoding="utf-8") as f:
            f.write(f"===== 单阶段精筛程序（表格输入）启动：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    except Exception:
        pass

    # 1. 从表格读取配对
    all_pairs = load_pairs_from_table(
        PAIRS_TABLE_PATH,
        COL_GPC_NAME, COL_GB_NAME,
        COL_GPC_PATH, COL_GB_PATH,
        COL_GPC_DESC, COL_GB_DESC,
    )
    total = len(all_pairs)
    log_print(f"待处理配对：{total} 对")

    if TEST_LIMIT is not None:
        all_pairs = all_pairs[:TEST_LIMIT]
        total = len(all_pairs)
        log_print(f"测试模式：仅处理前 {total} 对")

    # 2. 加载模型
    load_refine_llm()

    # 3. 处理每一对
    results: List[Dict[str, Any]] = []
    missing_nodes = []
    save_every = int(RUN_CONFIG.get("save_every", 50))
    ok_cnt = 0
    fail_cnt = 0
    not_found_cnt = 0

    # ===== 新增：进度条 =====
    pbar = tqdm(
        all_pairs,
        desc="Refine judging",
        total=total,
        ncols=150,
        file=sys.stdout,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    )

    for idx, pair in enumerate(pbar, start=1):
        gpc_name = pair["gpc_name"]
        gb_name = pair["gb_name"]
        gpc_node = pair["gpc_node"]
        gb_node = pair["gb_node"]

        # 每对的详细日志只写文件，不打到 stdout，避免打断进度条
        log_print(f"进度 {idx}/{total}｜GPC={gpc_name}｜GB={gb_name}", to_stdout=False)

        if gpc_node is None or gb_node is None:
            missing_types = []
            if gpc_node is None:
                missing_types.append("GPC")
            if gb_node is None:
                missing_types.append("GB")
            missing_nodes.append({
                "gpc_name": gpc_name,
                "gb_name": gb_name,
                "missing": "+".join(missing_types)
            })
            log_print(f"⚠️ 未找到节点：{', '.join(missing_types)}，跳过判断", to_stdout=False)
            results.append({
                "gpc_name": gpc_name, "gb_name": gb_name,
                "refine_decision": "", "refine_relation": "", "refine_explanation": "",
                "refine_raw": "", "retry_used": 0, "status": "not_found",
                "gpc_path": "", "gpc_desc": "", "gb_path": "", "gb_desc": "",
            })
            not_found_cnt += 1
            time.sleep(float(RUN_CONFIG.get("sleep_sec", 0.0)))
            # 更新进度条
            _update_pbar(pbar, ok_cnt, fail_cnt, not_found_cnt, idx)
            continue

        prompt = build_refine_prompt(gpc_node, gb_node)

        raw = ""
        parsed = None
        retry_used = 0
        try:
            raw = _refine_generate(prompt)
            parsed = parse_refine_output(raw)
            retry_times = int(RUN_CONFIG.get("retry_times_on_parse_fail", 0))
            while parsed is None and retry_used < retry_times:
                retry_used += 1
                log_print(f"⚠️ 精筛解析失败，重试 {retry_used}/{retry_times}", to_stdout=False)
                raw = _refine_generate(enforce_retry_prompt(prompt))
                parsed = parse_refine_output(raw)
            if parsed is None:
                log_print(f"⚠️ 解析失败，将记录为 parse_fail", to_stdout=False)
        except Exception as e:
            log_print(f"❌ 精筛调用异常：{type(e).__name__}: {str(e)}", to_stdout=False)
            parsed = None
            raw = raw or str(e)

        if parsed is None:
            results.append({
                "gpc_name": gpc_name, "gb_name": gb_name,
                "refine_decision": "", "refine_relation": "", "refine_explanation": "",
                "refine_raw": _short(raw, int(RUN_CONFIG.get("print_raw_output_chars", 600))),
                "retry_used": retry_used, "status": "parse_fail",
                "gpc_path": gpc_node.get("path", ""), "gpc_desc": gpc_node.get("desc", ""),
                "gb_path": gb_node.get("path", ""), "gb_desc": gb_node.get("desc", ""),
            })
            fail_cnt += 1
        else:
            results.append({
                "gpc_name": gpc_name, "gb_name": gb_name,
                "refine_decision": parsed.decision, "refine_relation": parsed.relation,
                "refine_explanation": parsed.explanation,
                "refine_raw": _short(parsed.raw_output, int(RUN_CONFIG.get("print_raw_output_chars", 600))),
                "retry_used": retry_used, "status": "ok",
                "gpc_path": gpc_node.get("path", ""), "gpc_desc": gpc_node.get("desc", ""),
                "gb_path": gb_node.get("path", ""), "gb_desc": gb_node.get("desc", ""),
            })
            ok_cnt += 1

        # 更新进度条
        _update_pbar(pbar, ok_cnt, fail_cnt, not_found_cnt, idx)

        # 中途保存
        if idx % save_every == 0:
            save_results_csv(results, OUTPUT_CSV)
            tqdm.write(
                f"[{idx}/{total}] 中途保存：ok={ok_cnt}, fail={fail_cnt}, not_found={not_found_cnt} "
                f"| LLM 调用 {_LLM_CALL_COUNT} 次 | 输出 {OUTPUT_CSV}"
            )

        time.sleep(float(RUN_CONFIG.get("sleep_sec", 0.0)))

    pbar.close()

    # 4. 最终保存
    save_results_csv(results, OUTPUT_CSV)
    log_print(f"💾 精筛结果已保存：{OUTPUT_CSV}（共{len(results)}条）")

    if missing_nodes:
        missing_df = pd.DataFrame(missing_nodes)
        missing_df.to_csv(MISSING_CSV, index=False, encoding="utf-8-sig")
        log_print(f"💾 未找到的节点列表已保存：{MISSING_CSV}（共{len(missing_df)}条）")
    else:
        log_print("✅ 所有节点均已找到！")

    # ===== 5. 成本统计 =====
    total_wall = time.time() - _PROGRAM_START
    total_min = total_wall / 60
    peak_gb = 0.0
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        try:
            peak_gb = round(torch.cuda.max_memory_allocated(device=device) / (1024 ** 3), 2)
        except Exception:
            peak_gb = 0.0

    processed = len(results)
    avg_wall_per_pair = total_wall / processed if processed else 0.0
    avg_llm_per_pair = _LLM_TOTAL_TIME / processed if processed else 0.0

    cost = {
        "total_pairs": processed,
        "ok_pairs": ok_cnt,
        "parse_fail_pairs": fail_cnt,
        "not_found_pairs": not_found_cnt,
        "llm_total_invocations": _LLM_CALL_COUNT,
        "end_to_end_seconds": round(total_wall, 2),
        "end_to_end_minutes": round(total_min, 2),
        "llm_total_seconds": round(_LLM_TOTAL_TIME, 2),
        "llm_total_minutes": round(_LLM_TOTAL_TIME / 60, 2),
        "avg_sec_per_pair_wall": round(avg_wall_per_pair, 3),
        "avg_sec_per_pair_llm": round(avg_llm_per_pair, 3),
        "peak_gpu_memory_gb": peak_gb,
        "device": str(device),
        "model_path": REFINE_LLM_CONFIG["model_path"],
    }
    with open(COST_STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(cost, f, ensure_ascii=False, indent=2)

    log_print("")
    log_print("=" * 60)
    log_print("📊 运行统计")
    log_print("=" * 60)
    log_print(f"处理总对数        : {processed}")
    log_print(f"成功 / 失败 / 未找到 : {ok_cnt} / {fail_cnt} / {not_found_cnt}")
    log_print(f"程序总耗时        : {total_wall:.2f} 秒（{total_min:.2f} 分钟）")
    log_print(f"LLM 调用次数      : {_LLM_CALL_COUNT}")
    log_print(f"LLM 总耗时        : {_LLM_TOTAL_TIME:.2f} 秒（{_LLM_TOTAL_TIME/60:.2f} 分钟）")
    log_print(f"平均每对耗时(墙钟) : {avg_wall_per_pair:.3f} 秒/对")
    log_print(f"平均每对耗时(LLM)  : {avg_llm_per_pair:.3f} 秒/对")
    log_print(f"峰值 GPU 显存     : {peak_gb} GB")
    log_print(f"结果文件          : {OUTPUT_CSV}")
    log_print(f"成本统计文件      : {COST_STATS_JSON}")
    log_print("=" * 60)
    log_print(f"===== 单阶段精筛程序结束：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")


def _update_pbar(pbar, ok_cnt: int, fail_cnt: int, not_found_cnt: int, idx: int) -> None:
    """更新进度条右侧的实时统计"""
    try:
        elapsed = time.time() - _PROGRAM_START if _PROGRAM_START else 0.0
        avg = elapsed / idx if idx else 0.0
        mem = 0.0
        device = REFINE_LLM_CONFIG["device"]
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            mem = round(torch.cuda.memory_allocated(device=device) / (1024 ** 3), 1)
        pbar.set_postfix({
            "ok": ok_cnt,
            "fail": fail_cnt,
            "LLM": _LLM_CALL_COUNT,
            "avg_s": round(avg, 2),
            "mem_GB": mem,
        })
    except Exception:
        pass


if __name__ == "__main__":
    main()