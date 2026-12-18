#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import meter
import judge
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
PAIRS_TABLE_PATH = "refine_input.csv"   # 改成你的表格路径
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

REFINE_LLM_CONFIG = dict(judge.OPTIONS, model_path=judge.MODEL, device="cuda:0", torch_dtype=torch.bfloat16)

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
        df = pd.read_csv(filepath, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    else:
        raise ValueError(f"不支持的表格格式：{filepath}")

    required = ["gpc_id","gb_id",col_gpc_name, col_gb_name, col_gpc_path, col_gb_path, col_gpc_desc, col_gb_desc]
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

        gpc_node = {"id": str(row["gpc_id"]), "name": gpc_name, "path": gpc_path, "desc": gpc_desc}
        gb_node  = {"id": str(row["gb_id"]), "name": gb_name,  "path": gb_path,  "desc": gb_desc}
        pairs.append({
            "gpc_name": gpc_name,
            "gb_name": gb_name,
            "gpc_node": gpc_node,
            "gb_node": gb_node,
        })
    log_print(f"✅ 从表格读取配对：{len(pairs)} 对（原始行数 {len(df)}）")
    return pairs
# ==========================================================


def load_refine_llm():
    global refine_model, refine_tokenizer
    refine_model, refine_tokenizer = judge.load()


def save_results_csv(results: List[Dict[str, Any]], out_path: str) -> None:
    try:
        out_df = pd.DataFrame(results)
        out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    except Exception as e:
        log_print(f"❌ 保存结果到 {out_path} 失败：{e}", to_stdout=False)


def main() -> None:
    global _PROGRAM_START, _LLM_CALL_COUNT, _LLM_TOTAL_TIME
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
                "gpc_id": (gpc_node or {}).get("id"), "gb_id": (gb_node or {}).get("id"),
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

        pair_key=(gpc_node["id"],gb_node["id"])
        cached_result=meter.fetch(pair_key)
        if cached_result is not None:
            results.append(cached_result)
            ok_cnt += 1
            continue
        r = judge.decide(refine_model, refine_tokenizer, gpc_node, gb_node)
        _LLM_CALL_COUNT += r.calls
        _LLM_TOTAL_TIME += r.elapsed
        raw, retry_used = r.raw_output, r.retry_used
        parsed = None if r.relation == "PARSE_FAIL" else r
        if parsed is None:
            results.append({
                "gpc_id": (gpc_node or {}).get("id"), "gb_id": (gb_node or {}).get("id"),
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
                "gpc_id": (gpc_node or {}).get("id"), "gb_id": (gb_node or {}).get("id"),
                "gpc_name": gpc_name, "gb_name": gb_name,
                "refine_decision": parsed.decision, "refine_relation": parsed.relation,
                "refine_explanation": parsed.explanation,
                "refine_raw": _short(parsed.raw_output, int(RUN_CONFIG.get("print_raw_output_chars", 600))),
                "retry_used": retry_used, "status": "ok",
                "gpc_path": gpc_node.get("path", ""), "gpc_desc": gpc_node.get("desc", ""),
                "gb_path": gb_node.get("path", ""), "gb_desc": gb_node.get("desc", ""),
            })
            meter.store(pair_key,results[-1])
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