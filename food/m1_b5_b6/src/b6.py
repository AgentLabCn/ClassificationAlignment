#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import meter

# ===================== 离线环境配置 =====================
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import random
import json
import time
import re
import gc
import sys
import signal
import argparse
import hashlib
import traceback
import fcntl

import torch
import judge
import pandas as pd

from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig,
)

# ===================== 随机种子 =====================
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ===================== 模型路径 =====================
EMBED_MODEL_NAME = "models/bge-large-zh-v1.5"
LLM_8B = "models/Qwen3-8B"
LLM_30B = "models/Qwen3-30B-A3B-Instruct-2507"

TARGET_DEVICE = "cuda:0"
JUDGE_MEMORY_FRACTION = 0.85

# ===================== 实验配置 =====================
RUN_CONFIGS = [
    {"name": "topk10_8b",  "top_k": 10, "gen_model": LLM_8B,  "judge_model": LLM_30B, "device": TARGET_DEVICE},
]
DEFAULT_CONFIG = "topk10_8b"

GEN_CONFIG = {
    "torch_dtype": torch.bfloat16,
    "max_new_tokens": 512,
    "do_sample": False,
    "repetition_penalty": 1.15,
    "no_repeat_ngram_size": 3,
}

JUDGE_CONFIG = dict(judge.OPTIONS, torch_dtype=torch.bfloat16, retry_times_on_parse_fail=judge.RETRIES)

SAVE_EVERY = 10
SLEEP_SEC = 0.02

PATH_GPC_JSON = "data/GPC.json"
PATH_GB_JSON = "data/GB.json"

OUTPUT_DIR = os.getcwd()  # 与本轮输出、定义、判定和成本放在同一独立目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_RAW_TPL     = os.path.join(OUTPUT_DIR, "genom_pred_raw_{}.json")
OUTPUT_SUPPL_TPL   = os.path.join(OUTPUT_DIR, "genom_pred_supplement_{}.json")
COST_STATS_TPL     = os.path.join(OUTPUT_DIR, "genom_cost_stats_{}.json")
CACHE_JUDGE_TPL    = os.path.join(OUTPUT_DIR, "genom_cache_{}.jsonl")
FAIL_LOG_TPL       = os.path.join(OUTPUT_DIR, "genom_parse_fail_{}.jsonl")
CACHE_DEF_TPL      = os.path.join(OUTPUT_DIR, "genom_def_cache_{}.jsonl")

# ===================== 全局状态 =====================
embed_model = None
llm_model = None
tokenizer = None
_CURRENT_MODEL_KEY = None

cnt_gen = 0
cnt_judge = 0
_PARSE_FAIL_COUNT = 0
_JUDGE_TOTAL_TIME = 0.0
_PROGRAM_START = 0.0
_CUDA_FAILED = False
_RUN_LOCK = None

# ★ 新增：信号状态（改为标志位，不再在信号处理器里直接退出）
_SIGTERM_RECEIVED = False
_SIGTERM_SIGNUM = None

VALID_RELATIONS = {"Equivalent", "Superordinate", "Subordinate", "Unrelated"}
RELATION_MAPPING = judge.RELATION_MAPPING

def _sig_handler(signum, frame):
    """只设置标志位，不抛异常；由主循环在安全点检查后退出。"""
    global _SIGTERM_RECEIVED, _SIGTERM_SIGNUM
    if _SIGTERM_RECEIVED:
        return
    _SIGTERM_RECEIVED = True
    _SIGTERM_SIGNUM = signum
    print(
        f"\n收到系统终止信号 {signum}，将在当前对子完成后安全退出并保存进度...",
        flush=True,
    )

signal.signal(signal.SIGTERM, _sig_handler)
try:
    signal.signal(signal.SIGHUP, _sig_handler)
except Exception:
    pass

# ===================== 通用工具函数 =====================
def clear_cuda_memory():
    gc.collect()
    if torch.cuda.is_available() and not _CUDA_FAILED:
        try:
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            print(f"CUDA 清理失败（不覆盖原异常）：{exc}", file=sys.stderr, flush=True)

def print_gpu_memory(label):
    if _CUDA_FAILED or not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info(0)
    a = torch.cuda.memory_allocated(0) / 2**30
    r = torch.cuda.memory_reserved(0) / 2**30
    rss = "unknown"
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            rss = next(line.strip() for line in f if line.startswith("VmRSS:"))
    except (OSError, StopIteration):
        pass
    print(f"[{label}] pid={os.getpid()} | allocated={a:.2f} GiB | reserved={r:.2f} GiB | GPU free={free / 2**30:.2f}/{total / 2**30:.2f} GiB | {rss}", flush=True)

def acquire_run_lock():
    global _RUN_LOCK
    _RUN_LOCK = open(os.path.join(OUTPUT_DIR, ".genom_run.lock"), "a+")
    try:
        fcntl.flock(_RUN_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        _RUN_LOCK.close()
        _RUN_LOCK = None
        raise RuntimeError("已有进程持有本输出目录的运行锁，请勿同时运行") from exc

def write_json(filepath, obj):
    tmp_path = filepath + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, filepath)

def append_jsonl(filepath, obj):
    """★ 修复版：先检查末字节是否为 \n（读操作），再以 ab 模式原子追加。"""
    payload = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

    # 读取检查：末字节不是 \n 则需要补换行，防止两行合并
    need_newline = False
    if os.path.exists(filepath):
        try:
            size = os.path.getsize(filepath)
            if size > 0:
                with open(filepath, "rb") as rf:
                    rf.seek(-1, os.SEEK_END)
                    need_newline = rf.read(1) != b"\n"
        except OSError:
            need_newline = False

    # 追加写入：ab 模式下的 write 是原子 append
    with open(filepath, "ab") as f:
        if need_newline:
            f.write(b"\n")
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())

def read_json(filepath, default=None):
    if not os.path.exists(filepath):
        return default
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def safe_cell(value):
    if value is None: return ""
    if isinstance(value, float) and pd.isna(value): return ""
    text = str(value).strip()
    if text.lower() in ("nan", "none"): return ""
    return text

def get_model_tag(model_path):
    if "8B" in model_path: return "8b"
    if "30B" in model_path: return "30b"
    return "unknown"

# ===================== 模型管理 =====================
def release_llm():
    global llm_model, tokenizer, _CURRENT_MODEL_KEY
    if llm_model is not None:
        print(f"释放旧 LLM：{_CURRENT_MODEL_KEY}", flush=True)
        llm_model = None
    tokenizer = None
    _CURRENT_MODEL_KEY = None
    clear_cuda_memory()

def load_embed_model(device):
    global embed_model
    if embed_model is None:
        print(f"加载 Embedding 模型：{EMBED_MODEL_NAME}", flush=True)
        embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    embed_model.to(device)
    embed_model.eval()

def release_embed_model():
    global embed_model
    if embed_model is not None:
        print("释放 Embedding 模型及 GPU 资源", flush=True)
        embed_model = None
    clear_cuda_memory()

def ensure_llm_loaded(model_path, device, stage="gen"):
    global llm_model, tokenizer, _CURRENT_MODEL_KEY
    model_key = (model_path, device, stage)
    if _CURRENT_MODEL_KEY == model_key and llm_model is not None and tokenizer is not None:
        return

    release_llm()
    print(f"加载 LLM：{model_path} -> {device}，stage={stage}", flush=True)

    if stage == "gen":
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        gpu_id = int(device.split(":")[1]) if ":" in device else 0
        max_memory = {gpu_id: "70GiB", "cpu": "200GiB"}
        llm_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=GEN_CONFIG["torch_dtype"],
            device_map="auto",
            max_memory=max_memory,
            local_files_only=True,
        )
    elif stage == "judge":
        llm_model, tokenizer = judge.load(model_path, device)
    else:
        raise ValueError(f"未知模型推理阶段：{stage}")

    llm_model.eval()
    _CURRENT_MODEL_KEY = model_key
    print(f"✅ LLM 加载完成：{model_path}，stage={stage}", flush=True)

# ===================== 数据加载 =====================
def load_taxonomy_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

# ===================== Chat Template =====================
def apply_gen_chat_template(messages):
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def gen_augmented_def(concept):
    global cnt_gen
    name = concept.get("name", "")
    desc = concept.get("description") or "无"
    path = concept.get("path") or ""
    parent_name = concept.get("parent_name", "")
    if not parent_name and " > " in path:
        parent_name = path.split(" > ")[-2]
    if not parent_name:
        parent_name = concept.get("parent_id") or "根节点，无父类"

    sys_prompt = (
        "你正在为「食品安全分类体系」中的一个概念生成定义，"
        "该定义将用于与「食品添加剂使用标准（GB 2760）分类体系」中的候选概念做对齐匹配。\n"
        "你是一名食品分类体系专家。你的任务是为给定的食品分类概念生成一段简洁、适配对齐任务的定义。"
        "定义需语义精准、可与相近概念明确区分，适合跨分类体系匹配使用。\n"
        "仅输出定义正文，不要额外解释、标题或复述概念。"
    )
    user_prompt = f"概念名称：{name}\n父类名称：{parent_name}\n层级路径：{path}\n官方描述：{desc}\n"
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
    text_in = apply_gen_chat_template(messages)
    inputs = tokenizer([text_in], return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        cnt_gen += 1
        meter.call()
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=GEN_CONFIG["max_new_tokens"],
            do_sample=GEN_CONFIG["do_sample"],
            repetition_penalty=GEN_CONFIG["repetition_penalty"],
            no_repeat_ngram_size=GEN_CONFIG["no_repeat_ngram_size"],
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    del inputs
    del outputs
    return response

def get_embedding_text_genom(concept, aug_def):
    name = concept.get("name", "")
    desc = concept.get("description") or ""
    parts = [name]
    if desc.strip(): parts.append(desc)
    parts.append(aug_def)
    return ". ".join(parts).strip()

# ===================== 定义缓存 =====================
def load_def_cache(cache_path):
    cache = {}
    if not os.path.exists(cache_path): return cache
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
                cache[str(obj["id"])] = obj["def"]
            except Exception:
                continue
    return cache

def append_def_cache(cache_path, node_id, aug_def):
    append_jsonl(cache_path, {"id": str(node_id), "def": aug_def})

# ===================== 阶段二：候选召回 =====================
def build_candidates(gpc_list, gb_list, def_cache, top_k, device):
    load_embed_model(device)
    print("准备 Embedding 编码文本...", flush=True)
    src_emb_text = [get_embedding_text_genom(c, def_cache["GPC::" + str(c["id"])]) for c in gpc_list]
    tgt_emb_text = [get_embedding_text_genom(c, def_cache["GB::" + str(c["id"])]) for c in gb_list]

    print("Encoding GPC embeddings...", flush=True)
    src_emb = embed_model.encode(src_emb_text, convert_to_tensor=True, batch_size=64).to(device)
    print("Encoding GB embeddings...", flush=True)
    tgt_emb = embed_model.encode(tgt_emb_text, convert_to_tensor=True, batch_size=64).to(device)

    gpc_candidates = {}
    print(f"开始 Top-K={top_k} 候选召回...", flush=True)
    for i, src_concept in enumerate(gpc_list):
        a_id = str(src_concept["id"])
        sim = torch.nn.functional.cosine_similarity(src_emb[i].unsqueeze(0), tgt_emb)
        topk_idx = torch.topk(sim, k=top_k).indices.tolist()
        exact_idx = [j for j, tgt_concept in enumerate(gb_list) if tgt_concept.get("name", "").strip() == src_concept.get("name", "").strip()]
        cand_idx = list(set(topk_idx + exact_idx))
        gpc_candidates[a_id] = [str(gb_list[j]["id"]) for j in cand_idx]
        del sim

    del src_emb
    del tgt_emb
    release_embed_model()
    total_candidates = sum(len(values) for values in gpc_candidates.values())
    print(f"✅ 候选召回完成，共 {total_candidates} 个候选类别对", flush=True)
    return gpc_candidates

# ===================== 阶段三：精筛 Prompt =====================
def genom_judge_pair(src_concept, tgt_concept, device, fail_log_path):
    global cnt_judge, _PARSE_FAIL_COUNT, _JUDGE_TOTAL_TIME
    def stop():
        if _SIGTERM_RECEIVED:
            raise SystemExit(128 + (_SIGTERM_SIGNUM or 15))
    r = judge.decide(llm_model, tokenizer, src_concept, tgt_concept, fail_log=fail_log_path, stop=stop)
    cnt_judge += r.calls
    _PARSE_FAIL_COUNT += r.parse_fails
    _JUDGE_TOTAL_TIME += r.elapsed
    return RELATION_MAPPING.get(r.relation, "PARSE_FAIL")


def load_judge_cache(cache_path):
    """★ 增强版：统计损坏行，便于定位。"""
    cache = {}
    fail_rounds = {}
    if not os.path.exists(cache_path):
        return cache, fail_rounds

    skipped_fail = 0
    corrupted_lines = 0
    total_lines = 0

    with open(cache_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            try:
                obj = json.loads(line)
                key = (str(obj["a_id"]), str(obj["b_id"]))
                relation = obj["rel"]
                if relation == "PARSE_FAIL":
                    skipped_fail += 1
                    fail_rounds[key] = fail_rounds.get(key, 0) + 1
                    continue
                if relation in VALID_RELATIONS:
                    cache[key] = relation
            except Exception as exc:
                corrupted_lines += 1
                if corrupted_lines <= 10:
                    print(f"⚠️ 缓存第 {line_no} 行解析失败（已跳过）：{exc}", flush=True)
                continue

    if skipped_fail:
        print(f"ℹ️ 缓存中存在 {skipped_fail} 条历史 PARSE_FAIL 记录，未成功判定的类别对将重新处理。", flush=True)
    if corrupted_lines:
        if corrupted_lines == 1:
            print(f"ℹ️ 缓存文件中存在 1 行损坏数据（通常是上次退出时最后一行不完整），已跳过。", flush=True)
        else:
            print(f"⚠️ 缓存文件中存在 {corrupted_lines} 行损坏数据（共 {total_lines} 行），已跳过。", flush=True)

    print(f"ℹ️ 缓存文件共 {total_lines} 行，其中损坏 {corrupted_lines} 行，有效判定 {len(cache)} 条。", flush=True)
    return cache, fail_rounds

def append_judge_cache(cache_path, a_id, b_id, relation):
    append_jsonl(cache_path, {"a_id": str(a_id), "b_id": str(b_id), "rel": relation})

# ===================== 成本统计 =====================
def write_cost_stats(cost_path, cfg, cfg_start, previous_cost, finished, pred_raw, pred_suppl, total_candidates, valid_candidates):
    session_wall = time.time() - cfg_start
    previous_cost = previous_cost or {}

    total_wall = float(previous_cost.get("end_to_end_seconds", 0)) + session_wall
    total_gen = int(previous_cost.get("gen_invocation", 0)) + cnt_gen
    total_judge = int(previous_cost.get("judge_invocation", 0)) + cnt_judge
    total_parse_fail = int(previous_cost.get("llm_parse_fail_invocations", 0)) + _PARSE_FAIL_COUNT
    total_judge_time = float(previous_cost.get("judge_total_seconds", 0)) + _JUDGE_TOTAL_TIME

    peak_gb = 0.0
    if not _CUDA_FAILED and torch.cuda.is_available() and str(cfg["device"]).startswith("cuda"):
        peak_gb = round(torch.cuda.max_memory_allocated(device=cfg["device"]) / (1024 ** 3), 2)
    peak_gb = max(peak_gb, float(previous_cost.get("peak_gpu_memory_gb", 0)))

    cost = {
        "config_name": cfg["name"], "top_k": cfg["top_k"],
        "gen_model_path": cfg["gen_model"], "judge_model_path": cfg["judge_model"], "device": cfg["device"],
        "judge_dtype": "bfloat16", "session_judge_backend": "transformers_single_gpu_active_moe",
        "session_allocator_memory_fraction": JUDGE_MEMORY_FRACTION, "cost_includes_prior_sessions": bool(previous_cost),
        "judge_do_sample": True, "judge_temperature": 0.2, "judge_top_p": 0.9,
        "judge_max_new_tokens": 1800, "judge_repetition_penalty": 1.05, "judge_no_repeat_ngram_size": 0,
        "judge_max_retries": 2, "base_seed": SEED, "seed_strategy": "pair_id_and_attempt_based",
        "llm_total_invocations": total_gen + total_judge, "gen_invocation": total_gen, "judge_invocation": total_judge,
        "end_to_end_seconds": round(total_wall, 2), "end_to_end_minutes": round(total_wall / 60, 2),
        "judge_total_seconds": round(total_judge_time, 2), "judge_total_minutes": round(total_judge_time / 60, 2),
        "peak_gpu_memory_gb": peak_gb, "total_candidate_pairs": total_candidates,
        "successfully_judged_pairs": valid_candidates, "unresolved_candidate_pairs": total_candidates - valid_candidates,
        "output_raw_mapping_pairs": len(pred_raw), "output_suppl_equivalent_only_pairs": len(pred_suppl),
        "llm_parse_fail_invocations": total_parse_fail, "session_gen_invocation": cnt_gen,
        "session_judge_invocation": cnt_judge, "session_parse_fail_invocations": _PARSE_FAIL_COUNT,
        "session_end_to_end_seconds": round(session_wall, 2), "completed": bool(finished),
        "sigterm_received_during_session": bool(_SIGTERM_RECEIVED),
    }
    for old_key, old_value in previous_cost.items():
        if ("peak" in old_key or "reserved" in old_key) and old_key not in cost:
            cost[old_key] = old_value
    write_json(cost_path, cost)
    return cost

# ===================== 单组实验 =====================
def process_config(cfg, gpc_list_all, gb_list_all):
    global cnt_gen, cnt_judge, _PARSE_FAIL_COUNT, _JUDGE_TOTAL_TIME

    name = cfg["name"]
    top_k = cfg["top_k"]
    device = cfg["device"]
    gen_model = cfg["gen_model"]
    judge_model = cfg["judge_model"]
    model_tag = get_model_tag(gen_model)

    out_raw_path = OUTPUT_RAW_TPL.format(name)
    out_suppl_path = OUTPUT_SUPPL_TPL.format(name)
    cost_path = COST_STATS_TPL.format(name)
    judge_cache_path = CACHE_JUDGE_TPL.format(name)
    def_cache_path = CACHE_DEF_TPL.format(model_tag)
    fail_log_path = FAIL_LOG_TPL.format(name)

    meter.repair_tail(def_cache_path)
    meter.repair_tail(judge_cache_path)
    previous_cost = read_json(cost_path, default={}) or {}

    if previous_cost.get("completed") and os.path.exists(judge_cache_path) and os.path.exists(out_raw_path) and os.path.exists(out_suppl_path):
        print(f"[{name}] 已完成，跳过。", flush=True)
        return True

    cnt_gen = 0
    cnt_judge = 0
    _PARSE_FAIL_COUNT = 0
    _JUDGE_TOTAL_TIME = 0.0

    cfg_start = time.time()
    release_llm()
    release_embed_model()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device=device)

    print(f"[{name}] 准备概念定义...", flush=True)
    def_cache = load_def_cache(def_cache_path)
    print(f"[{name}] 恢复 {len(def_cache)} 条概念定义", flush=True)

    missing_gpc = [c for c in gpc_list_all if "GPC::" + str(c["id"]) not in def_cache]
    missing_gb = [c for c in gb_list_all if "GB::" + str(c["id"]) not in def_cache]
    print(f"[{name}] 缺失定义：GPC={len(missing_gpc)}，GB={len(missing_gb)}", flush=True)

    if missing_gpc or missing_gb:
        ensure_llm_loaded(gen_model, device, stage="gen")
        for concept in tqdm(missing_gpc, desc=f"Gen def (GPC) [{model_tag}]", ncols=140):
            concept_id = "GPC::" + str(concept["id"])
            if concept_id in def_cache: continue
            if _SIGTERM_RECEIVED:
                raise SystemExit(128 + (_SIGTERM_SIGNUM or 15))
            definition = meter.retry_item(concept_id, lambda: gen_augmented_def(concept),
                                          lambda text: bool(text and text.strip()))
            if not definition or not definition.strip():
                raise RuntimeError(f"{concept_id} 定义重试后仍为空，保留已完成进度")
            def_cache[concept_id] = definition
            append_def_cache(def_cache_path, concept_id, definition)
        for concept in tqdm(missing_gb, desc=f"Gen def (GB) [{model_tag}]", ncols=140):
            concept_id = "GB::" + str(concept["id"])
            if concept_id in def_cache: continue
            if _SIGTERM_RECEIVED:
                raise SystemExit(128 + (_SIGTERM_SIGNUM or 15))
            definition = meter.retry_item(concept_id, lambda: gen_augmented_def(concept),
                                          lambda text: bool(text and text.strip()))
            if not definition or not definition.strip():
                raise RuntimeError(f"{concept_id} 定义重试后仍为空，保留已完成进度")
            def_cache[concept_id] = definition
            append_def_cache(def_cache_path, concept_id, definition)
        release_llm()
    else:
        print(f"[{name}] 所有概念定义均已缓存，无需重新加载定义生成模型。", flush=True)

    expected_defs = {"GPC::" + str(x["id"]) for x in gpc_list_all} | {"GB::" + str(x["id"]) for x in gb_list_all}
    if set(def_cache) != expected_defs or any(not v.strip() for v in def_cache.values()):
        raise RuntimeError("定义缓存数量、键或内容不合格，请检查缓存后再运行")
    print(f"[{name}] encoding embeddings...", flush=True)
    gpc_candidates = build_candidates(gpc_list_all, gb_list_all, def_cache, top_k, device)
    del def_cache
    release_embed_model()
    clear_cuda_memory()

    candidate_keys = {(a_id, b_id) for a_id, b_ids in gpc_candidates.items() for b_id in b_ids}
    total_candidates = len(candidate_keys)
    snapshot=os.path.join(OUTPUT_DIR, "candidates.json")
    if os.path.isfile(snapshot) and read_json(snapshot,default=None)!=gpc_candidates:
        raise RuntimeError("续跑时检索结果发生变化，停止使用旧判定")
    write_json(snapshot, gpc_candidates)

    print(f"[{name}] 加载判定缓存...", flush=True)
    judge_cache, fail_rounds = load_judge_cache(judge_cache_path)
    cached_candidates = sum(judge_cache.get(key) in VALID_RELATIONS for key in candidate_keys)

    print(f"[{name}] 实际候选类别对：{total_candidates}", flush=True)
    print(f"[{name}] 从新版缓存恢复 {cached_candidates} 个有效判定对子", flush=True)
    print(f"[{name}] 剩余待判定类别对：{total_candidates - cached_candidates}", flush=True)

    gb_id_to_concept = {str(c["id"]): c for c in gb_list_all}

    def assemble_results():
        results = []
        for src_concept in gpc_list_all:
            a_id = str(src_concept["id"])
            for b_id in gpc_candidates.get(a_id, []):
                relation = judge_cache.get((a_id, b_id))
                if relation in ("Equivalent", "Superordinate", "Subordinate"):
                    results.append({"a_id": src_concept["id"], "b_id": b_id, "relation": relation})
        return results

    def save_current_results():
        pred_raw = assemble_results()
        pred_suppl = [r for r in pred_raw if r["relation"] == "Equivalent"]
        valid_candidates = sum(judge_cache.get(key) in VALID_RELATIONS for key in candidate_keys)
        finished = (valid_candidates == total_candidates)
        write_json(out_raw_path, pred_raw)
        write_json(out_suppl_path, pred_suppl)
        cost = write_cost_stats(cost_path, cfg, cfg_start, previous_cost, finished, pred_raw, pred_suppl, total_candidates, valid_candidates)
        return finished, pred_raw, pred_suppl, cost

    pbar = None
    finished = False
    try:
        if cached_candidates < total_candidates:
            print(f"[{name}] 切换精筛判定模型 -> {judge_model}", flush=True)
            ensure_llm_loaded(judge_model, device, stage="judge")

        print(f"[{name}] 开始精筛关系判定", flush=True)
        print(f"[{name}] temperature=0.2，top_p=0.9，repetition_penalty=1.05，no_repeat_ngram_size=0，max_new_tokens=1800", flush=True)

        pbar = tqdm(total=total_candidates, initial=cached_candidates, desc=f"[{name}] judging", ncols=150, file=sys.stdout)

        processed_new = 0
        session_failed_pairs = 0

        for src_concept in gpc_list_all:
            if _SIGTERM_RECEIVED:
                break
            a_id = str(src_concept["id"])
            for b_id in gpc_candidates.get(a_id, []):
                if _SIGTERM_RECEIVED:
                    break
                key = (a_id, b_id)
                if judge_cache.get(key) in VALID_RELATIONS:
                    continue
                tgt_concept = gb_id_to_concept[b_id]
                relation = genom_judge_pair(src_concept, tgt_concept, device, fail_log_path)
                append_judge_cache(judge_cache_path, a_id, b_id, relation)
                if relation in VALID_RELATIONS:
                    judge_cache[key] = relation
                else:
                    session_failed_pairs += 1
                    fail_rounds[key] = fail_rounds.get(key, 0) + 1
                processed_new += 1
                pbar.update(1)
                mem_gb = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 1)
                pbar.set_postfix({"LLM": cnt_judge, "parse_fail": _PARSE_FAIL_COUNT, "failed_pairs": session_failed_pairs, "mem_GB": mem_gb})

                if processed_new % SAVE_EVERY == 0:
                    _, pred_raw, _, cost = save_current_results()
                    print_gpu_memory(f"{name} checkpoint")
                    tqdm.write(f"[{name}] 中途保存：valid={cost['successfully_judged_pairs']}/{total_candidates} | LLM={cnt_judge} | fail={_PARSE_FAIL_COUNT} | raw={len(pred_raw)}")
                time.sleep(SLEEP_SEC)
    finally:
        if pbar is not None:
            pbar.close()
        try:
            finished, pred_raw, pred_suppl, cost = save_current_results()
        except Exception as exc:
            print(f"⚠️ finally 中保存结果失败：{exc}", file=sys.stderr, flush=True)
            finished = False
            pred_raw, pred_suppl = [], []
            cost = {"successfully_judged_pairs": 0, "unresolved_candidate_pairs": total_candidates,
                    "judge_invocation": cnt_judge, "end_to_end_minutes": 0, "peak_gpu_memory_gb": 0}

        print("\n" + "=" * 70, flush=True)
        print(f"[{name}] 本轮实验统计", flush=True)
        print(f"候选类别对总数：{total_candidates}", flush=True)
        print(f"成功判定类别对：{cost.get('successfully_judged_pairs', 0)}", flush=True)
        print(f"剩余未成功判定：{cost.get('unresolved_candidate_pairs', total_candidates)}", flush=True)
        print(f"本次定义生成调用次数：{cnt_gen}", flush=True)
        print(f"本次精筛模型调用次数：{cnt_judge}", flush=True)
        print(f"累计精筛模型调用次数：{cost.get('judge_invocation', cnt_judge)}", flush=True)
        print(f"本次解析失败次数：{_PARSE_FAIL_COUNT}", flush=True)
        print(f"有效映射关系数量：{len(pred_raw)}", flush=True)
        print(f"等价映射关系数量：{len(pred_suppl)}", flush=True)
        print(f"累计运行时间：{cost.get('end_to_end_minutes', 0)} min", flush=True)
        print(f"峰值显存：{cost.get('peak_gpu_memory_gb', 0)} GiB", flush=True)
        print(f"实验完成状态：{finished}", flush=True)
        print(f"是否收到 SIGTERM：{_SIGTERM_RECEIVED}", flush=True)
        print(f"原始结果文件：{out_raw_path}", flush=True)
        print(f"等价关系文件：{out_suppl_path}", flush=True)
        print(f"成本统计文件：{cost_path}", flush=True)
        print(f"判定缓存文件：{judge_cache_path}", flush=True)
        print("=" * 70, flush=True)

        release_llm()
        release_embed_model()

    if not finished:
        print(f"[{name}] 仍有类别对未成功判定，下次运行将从断点继续。", flush=True)

    return finished

# ===================== 主程序 =====================
def main_process(selected_config):
    global _PROGRAM_START
    _PROGRAM_START = time.time()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 GPU 环境变量。")

    if torch.cuda.device_count() != 1:
        raise RuntimeError("此版本只支持一个可见 GPU，请设置 CUDA_VISIBLE_DEVICES，如 CUDA_VISIBLE_DEVICES=2")

    acquire_run_lock()
    print(f"单卡稳定版 | PID={os.getpid()} | allocator cap={JUDGE_MEMORY_FRACTION:.0%}", flush=True)
    print(f"可见 GPU 数量：{torch.cuda.device_count()}", flush=True)
    print(f"当前使用设备：{TARGET_DEVICE}", flush=True)
    print(f"GPU 名称：{torch.cuda.get_device_name(TARGET_DEVICE)}", flush=True)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}", flush=True)
    print(f"新版实验输出目录：{OUTPUT_DIR}", flush=True)

    src_nodes_all = load_taxonomy_json(PATH_GPC_JSON)
    tgt_nodes_all = load_taxonomy_json(PATH_GB_JSON)
    id_set = {row["id"] for row in src_nodes_all}
    gpc_list = [x for x in src_nodes_all if x["id"] in id_set]
    if not (len(id_set) == len(gpc_list) == len({x["id"] for x in gpc_list}) and len(tgt_nodes_all) == 357):
        raise ValueError("源或目标 ID 不完整")

    if not gpc_list or not tgt_nodes_all:
        raise ValueError("源分类体系或目标分类体系为空。")

    print(f"本次 GPC ID 数量：{len(id_set)}", flush=True)
    print(f"过滤后 GPC 数量：{len(gpc_list)} / 全量 {len(src_nodes_all)}", flush=True)
    print(f"GB 数量：{len(tgt_nodes_all)}", flush=True)

    gpc_ids = {str(c["id"]) for c in gpc_list}
    gb_ids = {str(c["id"]) for c in tgt_nodes_all}
    overlap_ids = gpc_ids & gb_ids
    if overlap_ids:
        print(f"⚠️ GPC 和 GB 存在 {len(overlap_ids)} 个相同节点 ID。已按体系分开缓存定义。", flush=True)

    if selected_config == "all":
        configs = RUN_CONFIGS
    else:
        configs = [cfg for cfg in RUN_CONFIGS if cfg["name"] == selected_config]

    if not configs:
        raise ValueError(f"未找到实验配置：{selected_config}")

    print(f"待执行配置：{[cfg['name'] for cfg in configs]}", flush=True)

    incomplete_configs = []
    for cfg in configs:
        if _SIGTERM_RECEIVED:
            print(f"收到终止信号，跳过剩余配置：{cfg['name']}", flush=True)
            incomplete_configs.append(cfg["name"])
            continue

        print("=" * 70, flush=True)
        print(f"开始配置：{cfg['name']}（top_k={cfg['top_k']}, gen={cfg['gen_model']}, judge={cfg['judge_model']}）", flush=True)
        print("=" * 70, flush=True)

        try:
            finished = process_config(cfg, gpc_list, tgt_nodes_all)
        except SystemExit:
            # 由 genom_judge_pair 的安全点抛出 → 已经过 process_config 的 finally 保存
            print(f"[{cfg['name']}] 收到 SIGTERM，已在安全点退出。", flush=True)
            finished = False

        if not finished:
            incomplete_configs.append(cfg["name"])

        if _SIGTERM_RECEIVED:
            break

    total_min = (time.time() - _PROGRAM_START) / 60
    print("\n" + "=" * 70, flush=True)
    if incomplete_configs:
        print(f"本轮执行结束，尚未完成的配置：{incomplete_configs}", flush=True)
    else:
        print("全部指定配置执行完毕！", flush=True)
    print(f"本轮总耗时：{total_min:.2f} min", flush=True)
    print("=" * 70, flush=True)

    return not incomplete_configs

# ===================== 程序入口 =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GenOM taxonomy alignment with unified 30B refinement")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, choices=[cfg["name"] for cfg in RUN_CONFIGS] + ["all"], help="选择实验配置，默认 topk10_8b；使用 all 运行全部配置")
    args = parser.parse_args()

    try:
        success = main_process(args.config)
        if _SIGTERM_RECEIVED:
            sys.exit(128 + (_SIGTERM_SIGNUM or 15))
        sys.exit(0 if success else 2)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("\n用户手动中断（Ctrl+C），保留已经保存的缓存。", flush=True)
        sys.exit(130)
    except Exception as e:
        traceback.print_exc()
        print(f"\n❌ 程序执行异常：{e}", flush=True)
        print("已有缓存将保留，排查问题后重新执行即可断点续传。", flush=True)
        sys.exit(1)
    finally:
        release_llm()
        release_embed_model()
        clear_cuda_memory()