# Inference functions adapted from the three supplied M1 scripts.
import os
import sys
import re
import time
from typing import Dict, Optional
from dataclasses import dataclass
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

log_print = print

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
    "save_every": 50,  # 每处理多少对保存一次，防止中断丢结果
}

refine_model = None

refine_tokenizer = None

_LLM_CALL_COUNT = 0  # LLM 调用次数（含重试）

_LLM_TOTAL_TIME = 0.0  # LLM 累计耗时（秒）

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
        refine_tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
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
            {
                "role": "system",
                "content": "你是一个只输出结果且不输出思考过程的分类关系判定器。",
            },
            {"role": "user", "content": prompt_content},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return tokenizer(prompt, return_tensors="pt")
    return tokenizer(prompt_content, return_tensors="pt")


def _refine_generate(prompt_content: str) -> str:
    global _LLM_CALL_COUNT, _LLM_TOTAL_TIME
    _t0 = time.time()  # ← 新增：开始计时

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
    _LLM_TOTAL_TIME += time.time() - _t0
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
        "你是书目本体的分类关系判定器。源体系为 源目录，目标体系为 目标目录。判断两个目录类别所覆盖的类别范围。\n"
        "任务：选择等价、包含、被包含或无。\n"
        "1) 等价：两个类别所指的类别范围基本相同。\n"
        "2) 包含：目标类别的范围落在源类别之内，源类别更广。\n"
        "3) 被包含：源类别的范围落在目标类别之内，目标类别更广。\n"
        "4) 无：不能成立等价或上述任一方向的上下位关系。主题相关、部分交叉或功能关联本身不足以构成映射。\n"
        "判断各自目录中的类别含义，不要求两套目录实际收录相同条目。\n"
        "【判定规则】\n"
        "1. 用类别名和各自的父路径理解适用范围；多条路径以 || 分隔。不能仅因跨体系层数或路径措辞不同而判无。\n"
        "2. 忽略不改变含义的标点、格式和同义措辞。括号中的举例与缩写可辅助理解；明确限制范围的修饰语应纳入判断。\n"
        "3. 描述缺失本身不是判无依据。有明确范围证据时选择最贴合的等价、包含或被包含；仅共享词语不足以证明范围相同。\n"
        "先确定类别指称的实体种类。出版物、人员、机构与事件可以通过作者、出版或举办等关系相连；这些联系本身不能建立类之间的上下位关系。\n"
        "分别核对两个命题：任意源类实例是否也属于目标类？任意目标类实例是否也属于源类？两者都成立时选等价；仅前者成立选被包含；仅后者成立选包含。严格上下位须有一项使较窄类别排除较广类别部分实例的实质区别。\n"
        "用标签、注释和路径支持这两个判断。某侧缺少描述或省略了祖先，只说明信息少；不要自动将其解释成该侧范围更广。如果只有主题联系或部分交叉，选无。\n"
        "按书目类所表示的实例理解名称。用父路径解释省略的中心词或形容词标签；参照注释分辨记录类型、文献类型和参与者角色。顶层位置可能源于层级描述稀疏，不能单凭路径较短判断其范围更广。\n"
        "写结论前用固定主语复核：源类 A 比目标类 B 宽，写“源包含目标”，标签只能是“包含”；源类 A 比 B 窄，写“源被目标包含”，标签只能是“被包含”。范围相同填“等价”；缺乏等价或上下位关系填“无”。最终标签必须与这句范围判断一致。\n"
        "先判关系。关系为等价、包含或被包含时，FINAL_DECISION 必须为是；关系为无时，必须为否。\n"
        "\n"
        "要求：\n"
        "A）允许输出长解释。\n"
        "C）不要输出 /<analysis>。\n"
        "D）最后必须以【两行结构化结论】收尾，且严格匹配以下格式（两行顺序可互换）：\n"
        "FINAL_DECISION: 是/否\n"
        "FINAL_RELATION: 等价/包含/被包含/无\n"
        "\n"
        f"源体系：\n- 名称：{gpc_name}\n- 路径：{gpc_path}\n- 描述：{gpc_desc}\n"
        f"\n目标体系：\n- 名称：{gb_name}\n- 路径：{gb_path}\n- 描述：{gb_desc}\n"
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
    if (relation == "无" and decision != "否") or (
        relation != "无" and decision != "是"
    ):
        return None
    cut_pos = cleaned.lower().rfind("final_decision")
    if cut_pos < 0:
        cut_pos = cleaned.lower().rfind("final_relation")
    explanation = cleaned[:cut_pos].strip() if cut_pos >= 0 else cleaned.strip()
    return RefineResult(
        decision=decision,
        relation=relation,
        explanation=explanation,
        raw_output=raw_resp or "",
    )


def enforce_retry_prompt(base_prompt: str) -> str:
    return (
        base_prompt
        + "\n【重试强约束】\n你必须丢弃之前输出。\n请在最后严格输出两行（两行顺序可互换）：\nFINAL_DECISION: 是/否\nFINAL_RELATION: 等价/包含/被包含/无\n并确保两行可被程序解析。\n"
    )
