Sources are pinned to [NVlabs/GDPO](https://github.com/NVlabs/GDPO/tree/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/verl-GDPO/verl) under Apache-2.0 (LICENSE).

- utils/reward_score/rlla.py is unmodified and used as a reference oracle.
- trainer/ppo/core_algos.py and utils/torch_functional.py contain selected unmodified function bodies. Unused definitions and imports are removed and the import path for verl_F is local.
- ToolRL-LICENSE covers the separately downloaded [ToolRL repository](https://github.com/qiancheng0/ToolRL/tree/8cee13ec0ca72f0461da372a93a6fd8140dbb840). See upstream for the source datasets and their terms.
