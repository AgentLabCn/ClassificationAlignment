# Inference functions adapted from the three supplied M1 scripts.
import os
import sys
import re
import time
from typing import Any, Dict, List, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

log_print = print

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

llm_model = None

llm_tokenizer = None

_LLM_CALL_COUNT = 0  # LLM 调用次数

_LLM_TOTAL_TIME = 0.0  # LLM 累计耗时（秒）

_ALLOWED_RELATIONS = ("等价", "包含", "被包含", "无")

_PAIRED_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)

_PAIRED_ANALYSIS_RE = re.compile(r"<analysis>[\s\S]*?</analysis>", flags=re.IGNORECASE)

_ANY_THINK_TAG_RE = re.compile(r"</?think[^>]*>", flags=re.IGNORECASE)

_ANY_ANALYSIS_TAG_RE = re.compile(r"</?analysis[^>]*>", flags=re.IGNORECASE)

_IDX_LINE_RE = re.compile(
    r"(?mi)^\s*IDX\s*=\s*(\d+)\s*[\t ]+\s*(是|否)\s*[|｜]\s*(等价|包含|被包含|无)\s*[|｜]\s*([^\r\n]+?)\s*$"
)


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


def load_llm_model() -> None:
    global llm_model, llm_tokenizer
    if llm_model is not None and llm_tokenizer is not None:
        return
    model_path = LLM_CONFIG["model_path"]
    log_print(f"开始加载LLM模型：{model_path}")
    if not os.path.exists(model_path):
        log_print(f"❌ 模型文件不存在：{model_path}")
        sys.exit(1)
    try:
        llm_tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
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


def build_batch_prompt_text_lines(
    gpc: Dict[str, Any], gb_batch: List[Dict[str, Any]]
) -> str:
    gpc_name = gpc.get("name", "无")
    gpc_path = gpc.get("path", "无")
    gpc_desc = gpc.get("desc", "无")
    expected_n = len(gb_batch)

    examples = (
        "示例（判断具体关系）：\n"
        "IDX=1\t是｜等价｜名称与描述均指向同一课程类别\n"
        "IDX=2\t是｜包含｜目标体系明显属于源体系的一个子类\n"
        "IDX=3\t是｜被包含｜源体系明显属于目标体系的一个子类\n"
        "IDX=4\t否｜无｜两者明显不相关，没有上下位关系\n"
    )

    header = (
        "你是大学课程目录分类关系判定器。源体系为 源目录，目标体系为 目标目录。判断的是目录类别所覆盖的课程范围，输出结构化行。\n"
        f"只能输出 {expected_n} 行，格式：IDX=i\\t是｜(等价/包含/被包含)｜理由 或 IDX=i\\t否｜无｜理由。\n"
        "\n"
        "【核心定义】\n"
        "- 等价：源体系和目标体系本质上是同一个课程类别（名称/描述指向同一概念）。\n"
        "- 包含：目标体系是源体系的一个**具体子类**（即目标体系属于源体系的范畴，但源体系更广义）。\n"
        "- 被包含：源体系是目标体系的一个**具体子类**（即源体系属于目标体系的范畴，但目标体系更广义）。\n"
        "- 无：两者既不等价，也不存在任何上下位从属关系。\n"
        "\n"
        "【判断规则（强调召回）】\n"
        "1. 优先从**课程目录语义**判断：如果目标体系是源体系的一种常见细分课程类别，或源体系是目标体系的一种常见细分课程类别，都应标记为“是”（包含/被包含）。\n"
        "2. 不要仅因名称不完全一致或属于不同分类体系就判定为“无”，重点关注类别语义及目录语境。\n"
        "3. 如果名称或描述中出现了明显的“包括”、“如”、“等”或其英文对应表达字样，应核对列举的对象是否涵盖对方类别，再判断方向。\n"
        "4. 用路径理解名称在各自目录中的范围；两个目录层数不同，不能只比深度。多条父路径以 || 分隔。\n"
        "5. 若确实无法找到任何上下位关联，才判为“无”。\n"
        "\n"
        "课程目录可按学科、教学层次或开课单位组织。两类课程共享学科或开课单位，只能提示主题接近；判断上下位时须核对一类课程的范围是否整体落入另一类。\n"
        "【理由要求】一句话说明依据，简洁清晰（10字左右）。\n"
        + examples
        + f"\n源体系：{gpc_name} | 路径：{gpc_path} | 描述：{gpc_desc}\n目标体系列表：\n"
    )

    gb_lines = []
    for idx, gb in enumerate(gb_batch, start=1):
        gb_lines.append(
            f"IDX={idx}\t名称：{gb.get('name', '无')} | 路径：{gb.get('path', '无')} | 描述：{gb.get('desc', '无')}"
        )
    return header + "\n".join(gb_lines) + "\n"


def build_chat_input(prompt_content: str):
    if hasattr(llm_tokenizer, "apply_chat_template"):
        messages = [
            {
                "role": "system",
                "content": "你是一个只输出结构化结果行的分类判定器。禁止输出思考过程。",
            },
            {"role": "user", "content": prompt_content},
        ]
        prompt = llm_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return llm_tokenizer(prompt, return_tensors="pt")
    return llm_tokenizer(prompt_content, return_tensors="pt")


def _do_generate(one_prompt_content: str) -> str:
    global _LLM_CALL_COUNT, _LLM_TOTAL_TIME

    _t0 = time.time()  # ← 新增：开始计时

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
    _LLM_TOTAL_TIME += time.time() - _t0

    return (resp or "").strip()


def _enforce_text_lines_prompt(base_prompt_content: str, expected_n: int) -> str:
    return (
        base_prompt_content
        + "\n现在必须且只能输出 "
        + str(expected_n)
        + " 行，每行严格格式化。\n"
    )


def parse_idx_lines(
    raw_resp: str, expected_n: int
) -> Tuple[List[Tuple[str, str, str]], int]:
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


def process_single_gpc(
    gpc: Dict[str, Any],
    gb_nodes: List[Dict[str, Any]],
    is_first_gpc: bool,
    gpc_seq: int,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    log_print(
        f"开始处理 源目录 #{gpc_seq}：{gpc.get('name', '')}（目标目录 类别数：{len(gb_nodes)}）"
    )
    all_candidates: List[Dict[str, Any]] = []
    first_gpc_all_judgments: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    parse_fail_records: List[Dict[str, Any]] = []

    gb_batches = chunk_list(gb_nodes, int(RUN_CONFIG["gb_batch_size"]))
    for b_idx, gb_batch in enumerate(gb_batches, start=1):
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
                    log_print(
                        f"🔄 源目录 #{gpc_seq} 批 {b_idx} 重试 {attempt}/{max_retries}"
                    )
                    retry_used = attempt

                parsed, ok_cnt = parse_idx_lines(raw_resp, expected_n)
                if ok_cnt == expected_n:
                    break
                else:
                    log_print(
                        f"⚠️ 源目录 #{gpc_seq} 批 {b_idx} 解析不完整（{ok_cnt}/{expected_n} 行成功），尝试 {attempt + 1}/{max_retries + 1}"
                    )
                    parsed = None
            except Exception as e:
                log_print(
                    f"❌ 生成/解析异常（源目录 #{gpc_seq} 批 {b_idx} 尝试 {attempt}）：{e}"
                )
                parsed = None

        if parsed is None or ok_cnt != expected_n:
            final_failed = True
            log_print(
                f"❌❌ 源目录 #{gpc_seq} 批 {b_idx} 经过 {max_retries} 次重试后仍然解析失败！将使用默认填充（{expected_n} 行全部标记为失败）"
            )
            parsed = [
                ("否", "无", f"解析失败：缺失IDX行（重试{max_retries}次后失败）")
                for _ in range(expected_n)
            ]
            ok_cnt = 0
        else:
            log_print(
                f"✅ 源目录 #{gpc_seq} 批 {b_idx} 解析成功（{ok_cnt}/{expected_n} 行）"
            )

        for i, (decision, relation, reason) in enumerate(parsed, start=1):
            gb = gb_batch[i - 1]
            rec = {
                "gpc_seq": gpc_seq,
                "gpc_id": str(gpc.get("id", "") or ""),
                "gpc_name": gpc.get("name", ""),
                "gb_id": str(gb.get("id", "") or ""),
                "gb_name": gb.get("name", ""),
                "decision": decision,
                "relation": relation,
                "reason": reason,
                "raw_output": _short(
                    raw_resp, int(RUN_CONFIG.get("print_raw_output_chars", 400))
                ),
                "batch_idx": b_idx,
                "retry_used": retry_used if not final_failed else max_retries,
            }
            all_rows.append(rec)
            if decision == "是" and relation in ("等价", "包含", "被包含"):
                all_candidates.append(rec)
            if "解析失败" in reason:
                parse_fail_records.append(rec)

        if parsed is not None and len(parsed) == expected_n:
            log_print(f"📋 源目录 #{gpc_seq} 批 {b_idx} 明细（共{expected_n}条）:")
            for idx_in_batch, (decision, relation, reason) in enumerate(
                parsed, start=1
            ):
                gb = gb_batch[idx_in_batch - 1]
                gb_name = gb.get("name", "未知")
                log_print(
                    f"  IDX={idx_in_batch}: 目标目录={gb_name} | {decision}｜{relation}｜{reason}"
                )
        else:
            log_print(
                f"⚠️ 无法打印明细，parsed 长度异常：{len(parsed) if parsed else 0}"
            )

        if not final_failed and parsed is not None:
            yes_count = sum(1 for d, r, _ in parsed if d == "是")
            no_count = expected_n - yes_count
            rel_counts = {}
            for _, r, _ in parsed:
                rel_counts[r] = rel_counts.get(r, 0) + 1
            rel_str = ", ".join(f"{k}:{v}" for k, v in rel_counts.items())
            log_print(
                f"📊 源目录 #{gpc_seq} 批 {b_idx}（共{expected_n}条）: 判定 是={yes_count}, 否={no_count} | 关系分布: {rel_str}"
            )
        else:
            log_print(
                f"📊 源目录 #{gpc_seq} 批 {b_idx}（共{expected_n}条）: 全量填充为 否｜无（解析失败）"
            )

        time.sleep(float(RUN_CONFIG.get("sleep_sec", 0.02)))

    if is_first_gpc:
        first_gpc_all_judgments = list(all_rows)
    return all_candidates, first_gpc_all_judgments, all_rows, parse_fail_records
