"""One final judgment path for B5, B6, M1. No benchmark labels are loaded."""
import hashlib, json, re, time
from types import SimpleNamespace
import torch
import meter
SEED = 42
RETRIES = 2
MEMORY_FRACTION = 0.85
MODEL = "models/Qwen3-30B-A3B-Instruct-2507"
SMALL = "models/Qwen3-8B"
OPTIONS = dict(do_sample=True, temperature=0.2, top_p=0.9, max_new_tokens=1800,
               repetition_penalty=1.05, no_repeat_ngram_size=0, use_cache=True)
_ALLOWED_RELATIONS = ("等价", "包含", "被包含", "无")
RELATION_MAPPING = {"等价": "Equivalent", "包含": "Superordinate", "被包含": "Subordinate", "无": "Unrelated"}

# ===================== 正则表达式 =====================
_PAIRED_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)
_PAIRED_ANALYSIS_RE = re.compile(r"<analysis>[\s\S]*?</analysis>", flags=re.IGNORECASE)
_ANY_THINK_TAG_RE = re.compile(r"</?think[^>]*>", flags=re.IGNORECASE)
_ANY_ANALYSIS_TAG_RE = re.compile(r"</?analysis[^>]*>", flags=re.IGNORECASE)
_FINAL_REL_RE = re.compile(r"(?mi)^\s*FINAL_RELATION\s*:\s*(等价|包含|被包含|无)\s*(?:<\|[^>]*\|>)?\s*$")
_FINAL_DEC_RE = re.compile(r"(?mi)^\s*FINAL_DECISION\s*:\s*(是|否)\s*(?:<\|[^>]*\|>)?\s*$")


def safe_cell(value):
    if value is None: return ""
    if isinstance(value, float) and value != value: return ""
    text = str(value).strip()
    if text.lower() in ("nan", "none"): return ""
    return text

def build_refine_prompt(gpc, gb):
    gpc_name = safe_cell(gpc.get("name", ""))
    gpc_path = safe_cell(gpc.get("path", ""))
    gpc_desc = safe_cell(gpc.get("description", ""))
    gb_name = safe_cell(gb.get("name", ""))
    gb_path = safe_cell(gb.get("path", ""))
    gb_desc = safe_cell(gb.get("description", ""))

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

def enforce_retry_prompt(base_prompt):
    return (
        base_prompt
        + "\n【重试强约束】\n"
        "你必须丢弃之前输出。\n"
        "请在最后严格输出两行（两行顺序可互换）：\n"
        "FINAL_DECISION: 是/否\n"
        "FINAL_RELATION: 等价/包含/被包含/无\n"
        "并确保两行可被程序解析。\n"
    )

def strip_think_blocks(text):
    text = text or ""
    text = re.sub(_PAIRED_THINK_RE, "", text)
    text = re.sub(_PAIRED_ANALYSIS_RE, "", text)
    text = re.sub(_ANY_THINK_TAG_RE, "", text)
    text = re.sub(_ANY_ANALYSIS_TAG_RE, "", text)
    return text.strip()

def strip_special_tokens(text):
    if not text: return ""
    return re.sub(r"<\|[^>]*\|>", "", text)

def parse_refine_output(raw_resp):
    cleaned = strip_think_blocks(raw_resp or "")
    cleaned = strip_special_tokens(cleaned)

    m_rel = None
    m_dec = None
    for match in _FINAL_REL_RE.finditer(cleaned):
        m_rel = match
    for match in _FINAL_DEC_RE.finditer(cleaned):
        m_dec = match

    if not m_rel or not m_dec: return None
    relation = (m_rel.group(1) or "").strip()
    decision = (m_dec.group(1) or "").strip()

    if relation not in _ALLOWED_RELATIONS: return None
    if decision not in ("是", "否"): return None
    if relation == "无" and decision != "否": return None
    if relation != "无" and decision != "是": return None

    return {"decision": decision, "relation": relation}

def set_pair_seed(a_id, b_id, attempt_index):
    seed_text = f"{SEED}|{a_id}|{b_id}|{attempt_index}"
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    pair_seed = int(digest[:8], 16)
    torch.manual_seed(pair_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(pair_seed)

def build_refine_chat_input(prompt_content, tokenizer, small):
    messages = [
        {"role": "system", "content": "你是一个只输出结果且不输出思考过程的分类关系判定器。"},
        {"role": "user", "content": prompt_content},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **({"enable_thinking": False} if small else {}))
    return tokenizer(prompt, return_tensors="pt")

def load(path=MODEL, device="cuda:0", accelerated=True):
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
    if path not in (MODEL, SMALL) or torch.cuda.device_count() != 1 or device != 'cuda:0':
        raise RuntimeError("请使用指定的本地模型和一张可见 GPU")
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=0)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map=None,
        low_cpu_mem_usage=True, local_files_only=True)
    model.generation_config = GenerationConfig(**OPTIONS)
    model.to(device)
    model.eval()
    if accelerated and path == MODEL:
        from fast_route import install
        install(model)
    print("judge", path, "BF16", OPTIONS, "seed", SEED, "retries", RETRIES, flush=True)
    return model, tok


def decide(model, tok, a, b, *, small=False, fail_log="judge_failures.jsonl", stop=None, trace=None):
    key = str(a["id"]), str(b["id"])
    def node(n):
        return {**n, "description": n.get("description", n.get("desc", ""))}
    base = build_refine_prompt(node(a), node(b))
    start = time.monotonic()
    calls = fails = 0
    parsed = None
    raw = ""
    for attempt in range(RETRIES+1):
        if stop:
            stop()
        set_pair_seed(*key, attempt)
        prompt = base if attempt == 0 else enforce_retry_prompt(base)
        try:
            inputs = build_refine_chat_input(prompt, tok, small)
            inputs = {k:v.to("cuda:0") for k,v in inputs.items()}
            with torch.no_grad():
                meter.call()
                calls += 1
                outputs = model.generate(**inputs, **OPTIONS, eos_token_id=tok.eos_token_id,
                                         pad_token_id=tok.pad_token_id,
                                         return_dict_in_generate=False, output_scores=False)
            offset = inputs["input_ids"].shape[1]
            if trace is not None:
                trace.append((attempt, offset, outputs[0].tolist()))
            ids = outputs[0][offset:]
            raw = (tok.decode(ids, skip_special_tokens=False) or "").strip()
            count = len(ids)
            del outputs, ids, inputs
        except Exception as exc:
            meter.retry_error(exc, key, attempt, RETRIES)
            continue
        parsed = parse_refine_output(raw)
        print("[judge]", *key, "attempt", attempt+1, "tokens", count, "elapsed_s",
              round(time.monotonic()-start,2), parsed or "PARSE_FAIL", flush=True)
        if parsed is not None:
            break
        fails += 1
        if fail_log:
            with open(fail_log, "a", encoding="utf-8") as f:
                print(json.dumps(dict(a_id=key[0], b_id=key[1], attempt_index=attempt,
                                      raw_output=raw, generated_tokens=count), ensure_ascii=False), file=f)
    return SimpleNamespace(**(parsed or dict(relation="PARSE_FAIL",decision="")),
        calls=calls, parse_fails=fails, elapsed=time.monotonic()-start, raw_output=raw,
        explanation=strip_special_tokens(strip_think_blocks(raw)).split("FINAL_")[0].strip(), retry_used=attempt)
