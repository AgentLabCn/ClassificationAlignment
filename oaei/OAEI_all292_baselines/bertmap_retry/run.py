from pathlib import Path
import sys
from deeponto import init_jvm
init_jvm("4g")
from deeponto.onto import Ontology
from deeponto.align.bertmap import BERTMapPipeline, DEFAULT_CONFIG_FILE
import deeponto.align.bertmap.bert_classifier as bc
native_args=bc.TrainingArguments
def positive_intervals(**kw):
    for key in ("logging_steps","eval_steps","save_steps"):
        if key in kw and kw[key]==0: kw[key]=1
    return native_args(**kw)
bc.TrainingArguments=positive_intervals
p=Path(__file__).resolve().parent.parent
task=sys.argv[1]
cfg=BERTMapPipeline.load_bertmap_config(DEFAULT_CONFIG_FILE)
cfg.known_mappings=None
cfg.bert.pretrained_path="models/bert-base-uncased"
cfg.output_path=str(p/"bertmap_retry"/"results"/task)
d=p/"bertmap_retry" if task=="g5" else p/"tasks"/task
BERTMapPipeline(Ontology(str(d/"source.owl"),reasoner_type="struct"),Ontology(str(d/"target.owl"),reasoner_type="struct"),cfg)
