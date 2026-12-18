from pathlib import Path
import sys
from deeponto import init_jvm
init_jvm("4g")
from deeponto.onto import Ontology
from deeponto.align.bertmap import BERTMapPipeline, DEFAULT_CONFIG_FILE
p=Path(__file__).parent
task=sys.argv[1]
cfg=BERTMapPipeline.load_bertmap_config(DEFAULT_CONFIG_FILE)
cfg.known_mappings=None
cfg.bert.pretrained_path="models/bert-base-uncased"
cfg.output_path=str(p/"results"/task/"BERTMap")
d=p/"tasks"/task
BERTMapPipeline(Ontology(str(d/"source.owl")),Ontology(str(d/"target.owl")),cfg)
