# Chinese food classification alignment benchmark

| File | Contents |
| --- | --- |
| `Food_Safety_Classification_System.json` | The Food Safety classification system obtained through a research collaboration, with 1,055 category nodes. This released file is the copy identified by the date string "2022-02-25" in its filename in the paper; its integrity can be verified with the `check` entry point of the food runners. The experiment scripts refer to this source classification as GPC. |
| `Food_Additive_Classification_System_GB_2760-2014.json` | The food additive classification system derived from Table E.1 of GB 2760–2014, with 357 category nodes. |
| `prior_reference.csv` | The 296 known related pairs used in the study, derived from a pre-existing cross-reference table. |
| `gold_standard.csv` | The 100 expert-adjudicated pairs. |
| `extended.csv` | The 300 pairs used in the extended evaluation, comprising the same 100 gold-standard pairs and 200 additional model-consensus pairs. |

Each taxonomy JSON contains node IDs, names, parent IDs, paths and descriptions. In the CSVs, `gpc_id` identifies the source category and `gb_id` identifies the target category. The `number` field preserves the study’s item number. The `dataset` field identifies the underlying subset. `gold+extended` marks the 100 expert-adjudicated pairs shared across the two evaluations.

For the prior reference set, 有关 indicates a known related pair. The annotated sets distinguish 等价 (equivalent), 包含 (source is superordinate), 被包含 (source is subordinate), and 无关联 (unrelated). The release files retain the Chinese labels and class text used in the experiments.
