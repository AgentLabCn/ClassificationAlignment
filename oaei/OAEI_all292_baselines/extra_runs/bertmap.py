from pathlib import Path
import runpy
from deeponto import init_jvm
init_jvm("4g")
from deeponto.align.mapping import EntityMapping
original = EntityMapping.read_table_mappings
def read_table(path, threshold=None, relation="<?rel>", is_reference=False):
    rows = original(path, threshold=None, relation=relation, is_reference=is_reference)
    return rows if is_reference or threshold is None else [r for r in rows if r.score >= threshold]
EntityMapping.read_table_mappings = staticmethod(read_table)
runpy.run_path(str(Path(__file__).resolve().parents[1]/"bertmap_retry/run.py"),run_name="__main__")
