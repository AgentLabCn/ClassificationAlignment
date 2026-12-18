"""Record the number of generate attempts and CUDA allocator peak per process."""
import atexit
import json
import os
import sys
import time
import platform

started = time.time()
stage = os.environ.get("JDIS_STAGE")
calls = 0

def call():
    global calls
    calls += 1

def finish():
    torch = sys.modules.get("torch")
    row = dict(stage=stage, generate_attempts=calls, start=started, end=time.time(),
               python=platform.python_version(), device=os.getenv("CUDA_VISIBLE_DEVICES"))
    for name in ("torch", "transformers", "sentence_transformers"):
        row[name] = getattr(sys.modules.get(name), "__version__", None)
    if torch and torch.cuda.is_initialized():
        row["peak_allocated_GiB"] = torch.cuda.max_memory_allocated(0)/(1024**3)
        row["gpu"] = torch.cuda.get_device_name(0)
    with open(stage+".meter.json", "w", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False, indent=2)

if stage:
    atexit.register(finish)

if not stage and os.path.basename(sys.argv[0]) in {"b5.py","b6.py","refine.py","coarse.py","root.py"}:
    raise SystemExit("请从运行包目录使用 python3 run.py 启动")

# Cache only successfully completed M1 decisions in the current isolated run.
import sqlite3
db=None
def fetch(key):
    global db
    if db is None:
        db=sqlite3.connect(stage+'.sqlite')
        db.execute("CREATE TABLE IF NOT EXISTS checkpoint (k TEXT PRIMARY KEY,v TEXT NOT NULL)")
    hit=db.execute("SELECT v FROM checkpoint WHERE k=?",(json.dumps(key),)).fetchone()
    return json.loads(hit[0]) if hit else None

def store(key,value):
    with db:
        db.execute("INSERT OR REPLACE INTO checkpoint VALUES (?,?)",(json.dumps(key),json.dumps(value,ensure_ascii=False)))


def retry_error(exc, key, attempt, limit=2):
    # Interrupted jobs, invalid environments, or persistent GPU faults need intervention.
    if isinstance(exc, (MemoryError, OSError, TypeError, KeyError, AssertionError)) and not isinstance(exc, (ConnectionError, TimeoutError)):
        raise exc
    if any(x in str(exc).lower() for x in (
            "out of memory", "device-side assert", "illegal memory access",
            "cuda error", "no space left", "invalid device ordinal")):
        raise exc
    print(f"[{stage}] {key} attempt {attempt+1}/{limit+1}: {exc}", flush=True)
    if attempt >= limit:
        raise exc
    time.sleep(2 ** attempt)


def retry_item(key, invoke, valid):
    """Repeat the original invocation, never edit the prompt or decoding arguments."""
    for index in range(3):
        try:
            result = invoke()
        except Exception as exc:
            retry_error(exc, key, index)
            continue
        if valid(result):
            return result
        print(f"[{stage}] {key} invalid output {index+1}/3", flush=True)
    return result


def repair_tail(file):
    """Preserve complete records if a write was killed mid-line."""
    from pathlib import Path
    path=Path(file)
    if not path.is_file() or not path.stat().st_size:
        return
    with path.open("rb+") as stream:
        data = stream.read()
        if data.endswith(b"\n"):
            return
        start = data.rfind(b"\n")+1
        try:
            json.loads(data[start:])
        except (ValueError, UnicodeError):
            Path(str(path)+".partial."+str(time.time_ns())).write_bytes(data[start:])
            stream.truncate(start)
        else:
            stream.write(b"\n")
        stream.flush()
        os.fsync(stream.fileno())
