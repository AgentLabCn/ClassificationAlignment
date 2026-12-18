import random
import json
import time
import re
import sys
import os
import meter
import judge
import signal
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

# 离线HF，禁止联网拉模型
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# 固定随机种子，保证可复现
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# ===================== CONFIG =====================
EMBED_MODEL_NAME = "models/bge-large-zh-v1.5"
LLM_8B  = "models/Qwen3-8B"
LLM_30B = "models/Qwen3-30B-A3B-Instruct-2507"

# 运行器每次只选择一个配置
RUN_CONFIGS = [
    {"name": "topk10_30b", "top_k": 10, "model_path": LLM_30B, "device": "cuda:0"},
]

GPC_JSON = "data/GPC.json"
GB_JSON  = "data/GB.json"

OUTPUT_JSON_TPL     = "./llms4om_result_{}.json"
COST_STATS_JSON_TPL = "./llms4om_cost_stats_{}.json"
CACHE_JSONL_TPL     = "./llms4om_cache_{}.jsonl"

SAVE_EVERY = 50


# ===================== 全局状态 =====================
_LLM_CALL_COUNT = 0
_LLM_TOTAL_TIME = 0.0
_LLM_PARSE_FAIL_COUNT = 0       # 本次运行新增的解析失败数（含重跑后新判定的）

embed_model = None
llm_model = None
tokenizer = None
_CURRENT_MODEL_PATH = None
_CURRENT_DEVICE = None

# ===================== 信号处理：SIGTERM / SIGHUP -> KeyboardInterrupt =====================
def _sig_handler(signum, frame):
    raise KeyboardInterrupt(f"Signal {signum} received")

signal.signal(signal.SIGTERM, _sig_handler)
try:
    signal.signal(signal.SIGHUP, _sig_handler)
except Exception:
    pass

# ===================== 模型管理 =====================
def load_embed_model():
    global embed_model
    if embed_model is not None:
        return
    print(f"加载 embedding 模型：{EMBED_MODEL_NAME}", flush=True)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME, device="cuda:0")
    embed_model.eval()

def ensure_llm_loaded(model_path, device):
    global llm_model, tokenizer, _CURRENT_MODEL_PATH, _CURRENT_DEVICE
    llm_model, tokenizer = judge.load(model_path, device)
    _CURRENT_MODEL_PATH, _CURRENT_DEVICE = model_path, device


def load_class_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    item_list = []
    for item in data:
        desc = item.get("description") or ""
        item_list.append({
            "id": item["id"],
            "name": item["name"],
            "path": item["path"],
            "description": desc,
            "raw_text": f"{item['name']} {desc}".strip(),
        })
    return item_list

# ===================== M1 精筛 Prompt（文字内容与 M1 完全一致，未改动） =====================
def llm_judge(source, target):
    global _LLM_CALL_COUNT, _LLM_TOTAL_TIME, _LLM_PARSE_FAIL_COUNT
    r = judge.decide(llm_model, tokenizer, source, target)
    _LLM_CALL_COUNT += r.calls
    _LLM_TOTAL_TIME += r.elapsed
    _LLM_PARSE_FAIL_COUNT += r.parse_fails
    return r.relation


def load_cache(cache_path):
    """
    读取缓存。跳过 rel == 'PARSE_FAIL' 的条目，让它们重新判定；
    其余已成功判定的对子照常恢复，不重复调 LLM。
    """
    cache = {}
    if not os.path.exists(cache_path):
        return cache
    skipped_fail = 0
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("rel") == "PARSE_FAIL":
                    skipped_fail += 1
                    continue
                cache[(str(obj["gpc_id"]), str(obj["gb_id"]))] = obj["rel"]
            except Exception:
                continue
    if skipped_fail:
        print(f"ℹ️ 缓存中有 {skipped_fail} 条 PARSE_FAIL，已跳过，将重新判定", flush=True)
    return cache

def append_cache(cache_path, gpc_id, gb_id, rel):
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(
            {"gpc_id": str(gpc_id), "gb_id": str(gb_id), "rel": rel},
            ensure_ascii=False,
        ) + "\n")
        f.flush()
        os.fsync(f.fileno())

# ===================== 结果保存 =====================
def save_result(gpc_list, gpc_topk_candidates, judge_cache, top_k, out_path,
                gb_id_orig, gb_id_to_name):
    res = []
    for gpc_item in gpc_list:
        gpc_id_str = str(gpc_item["id"])
        if gpc_id_str not in gpc_topk_candidates:
            continue
        for gb_id_str in gpc_topk_candidates[gpc_id_str][:top_k]:
            rel = judge_cache.get((gpc_id_str, gb_id_str))
            if rel is None:
                continue
            res.append({
                "gpc_id": gpc_item["id"],
                "gpc_name": gpc_item["name"],
                "gb_id": gb_id_orig.get(gb_id_str, gb_id_str),
                "gb_name": gb_id_to_name.get(gb_id_str, ""),
                "predict_relation": rel,
            })
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

# ===================== 单个配置处理 =====================
def process_config(cfg, gpc_list, gb_list, judge_cache, cache_path, out_path):
    top_k = cfg["top_k"]
    max_k = min(top_k, len(gb_list))

    print(f"[{cfg['name']}] 预计算 GB Embeddings ...", flush=True)
    pool_texts = [x["raw_text"] for x in gb_list]
    pool_emb = embed_model.encode(
        pool_texts, convert_to_tensor=True, batch_size=64, show_progress_bar=True
    )

    gb_id_orig    = {str(gb["id"]): gb["id"] for gb in gb_list}
    gb_id_to_name = {str(gb["id"]): gb["name"] for gb in gb_list}

    gpc_topk_candidates = {}
    total = len(gpc_list)

    pbar = tqdm(
        gpc_list,
        desc=f"[{cfg['name']}] judging",
        total=total,
        ncols=150,
        file=sys.stdout,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    finished = False
    try:
        for idx, gpc_item in enumerate(pbar):
            gpc_id_str = str(gpc_item["id"])

            query_emb = embed_model.encode(gpc_item["raw_text"], convert_to_tensor=True)
            sim_scores = torch.cosine_similarity(query_emb, pool_emb, dim=-1)
            topk_idx = torch.topk(sim_scores, k=max_k).indices.tolist()
            candidates = [gb_list[i] for i in topk_idx]
            gpc_topk_candidates[gpc_id_str] = [str(c["id"]) for c in candidates]

            for cand in candidates:
                gb_id_str = str(cand["id"])
                key = (gpc_id_str, gb_id_str)
                if key not in judge_cache:
                    rel = llm_judge(gpc_item, cand)
                    judge_cache[key] = rel
                    append_cache(cache_path, gpc_id_str, gb_id_str, rel)

            pbar.set_postfix({
                "LLM": _LLM_CALL_COUNT,
                "fail": _LLM_PARSE_FAIL_COUNT,
                "cache": len(judge_cache),
                "mem_GB": round(torch.cuda.memory_allocated(_CURRENT_DEVICE) / (1024 ** 3), 1),
            })

            if (idx + 1) % SAVE_EVERY == 0:
                save_result(gpc_list, gpc_topk_candidates, judge_cache,
                            top_k, out_path, gb_id_orig, gb_id_to_name)
                tqdm.write(f"[{cfg['name']}] [{idx+1}/{total}] 中途保存：LLM={_LLM_CALL_COUNT}, "
                           f"fail={_LLM_PARSE_FAIL_COUNT}, cache={len(judge_cache)}")

        finished = all(v != "PARSE_FAIL" for v in judge_cache.values())
    finally:
        pbar.close()
        save_result(gpc_list, gpc_topk_candidates, judge_cache,
                    top_k, out_path, gb_id_orig, gb_id_to_name)
        print(f"[{cfg['name']}] 结果已保存：{out_path}（finished={finished}）", flush=True)

    return finished

# ===================== 单个配置入口 =====================
def run_one_config(cfg, gpc_list, gb_list):
    global _LLM_CALL_COUNT, _LLM_TOTAL_TIME, _LLM_PARSE_FAIL_COUNT, _CURRENT_DEVICE

    name       = cfg["name"]
    out_path   = OUTPUT_JSON_TPL.format(name)
    cost_path  = COST_STATS_JSON_TPL.format(name)
    cache_path = CACHE_JSONL_TPL.format(name)

    # 已完成则跳过
    if os.path.exists(cost_path):
        try:
            with open(cost_path, "r", encoding="utf-8") as f:
                c = json.load(f)
            if c.get("completed") and c.get("output_parse_fail_pairs")==0:
                print(f"[{name}] 已完成，跳过。", flush=True)
                return
        except Exception:
            pass

    # 重置本配置本次运行统计
    _LLM_CALL_COUNT = 0
    _LLM_TOTAL_TIME = 0.0
    _LLM_PARSE_FAIL_COUNT = 0

    cfg_start = time.time()
    device = cfg["device"]
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        try:
            torch.cuda.reset_peak_memory_stats(device=device)
        except Exception:
            pass

    ensure_llm_loaded(cfg["model_path"], device)
    _CURRENT_DEVICE = device

    meter.repair_tail(cache_path)
    judge_cache = load_cache(cache_path)
    cached_parse_fail = sum(1 for v in judge_cache.values() if v == "PARSE_FAIL")
    print(f"[{name}] 从缓存恢复 {len(judge_cache)} 个已判定对子"
          f"（其中历史 PARSE_FAIL {cached_parse_fail} 个）", flush=True)

    try:
        finished = process_config(cfg, gpc_list, gb_list, judge_cache, cache_path, out_path)
    except KeyboardInterrupt:
        _write_cost(name, cfg, cfg_start, device, out_path, cost_path,
                    finished=False, cached_parse_fail=cached_parse_fail)
        raise

    _write_cost(name, cfg, cfg_start, device, out_path, cost_path,
                finished=finished, cached_parse_fail=cached_parse_fail)

def _write_cost(name, cfg, cfg_start, device, out_path, cost_path, finished, cached_parse_fail):
    total_wall = time.time() - cfg_start
    peak_gb = 0.0
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        try:
            peak_gb = round(torch.cuda.max_memory_allocated(device=device) / (1024 ** 3), 2)
        except Exception:
            pass

    res = []
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                res = json.load(f)
        except Exception:
            res = []

    non_unrelated = sum(
        1 for x in res if x.get("predict_relation", "").strip() not in ("无", "PARSE_FAIL")
    )
    parse_fail_cnt = sum(
        1 for x in res if x.get("predict_relation", "").strip() == "PARSE_FAIL"
    )

    cost = {
        "config_name": name,
        "top_k": cfg["top_k"],
        "model_path": cfg["model_path"],
        "device": device,
        **judge.OPTIONS, "base_seed":judge.SEED, "retry_times":judge.RETRIES, "judge_dtype":"bfloat16",
        "llm_total_invocations": _LLM_CALL_COUNT,
        "judge_invocation": _LLM_CALL_COUNT,
        "end_to_end_seconds": round(total_wall, 2),
        "end_to_end_minutes": round(total_wall / 60, 2),
        "llm_total_seconds": round(_LLM_TOTAL_TIME, 2),
        "peak_gpu_memory_gb": peak_gb,
        "output_total_pairs": len(res),
        "output_non_unrelated_pairs": non_unrelated,
        "output_parse_fail_pairs": parse_fail_cnt,
        "llm_parse_fail_invocations_this_run": _LLM_PARSE_FAIL_COUNT,
        "cached_parse_fail_pairs": cached_parse_fail,
        "completed": bool(finished),
    }
    with open(cost_path, "w", encoding="utf-8") as f:
        json.dump(cost, f, ensure_ascii=False, indent=2)
    print(f"[{name}] 成本统计已保存：{cost_path}（completed={finished}, "
          f"本次新增fail={_LLM_PARSE_FAIL_COUNT}, 结果总fail={parse_fail_cnt}）", flush=True)

# ===================== 主程序 =====================
if __name__ == "__main__":
    program_start = time.time()

    gpc_list_all = load_class_json(GPC_JSON)
    gb_list = load_class_json(GB_JSON)

    id_set = {row["id"] for row in gpc_list_all}
    gpc_list = [x for x in gpc_list_all if x["id"] in id_set]
    if not (len(id_set) == len(gpc_list) == len({x["id"] for x in gpc_list}) and len(gb_list) == 357):
        raise ValueError("源或目标 ID 不完整")

    print(f"本次 GPC ID 数量: {len(id_set)}", flush=True)
    print(f"过滤后GPC数量: {len(gpc_list)} / 全量 {len(gpc_list_all)}", flush=True)
    print(f"GB数量: {len(gb_list)}", flush=True)
    print(f"待执行配置: {[c['name'] for c in RUN_CONFIGS]}", flush=True)
    print("Final judgment", judge.OPTIONS, flush=True)

    load_embed_model()

    for cfg in [c for c in RUN_CONFIGS if c["name"] == os.environ["JDIS_CONFIG"]]:
        print("=" * 70, flush=True)
        print(f"开始配置：{cfg['name']}（top_k={cfg['top_k']}, model={cfg['model_path']}）", flush=True)
        print("=" * 70, flush=True)
        run_one_config(cfg, gpc_list, gb_list)

    total_min = (time.time() - program_start) / 60
    print("=" * 70, flush=True)
    print(f"全部配置执行完毕！总耗时: {total_min:.2f} min", flush=True)
    print("=" * 70, flush=True)