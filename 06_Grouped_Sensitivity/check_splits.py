"""Verify saved grouped partitions without loading a model or original ZIP."""
from pathlib import Path
import importlib.util
root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('grouped_runner',root/'code/run_grouped_dora.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
for ds in m.LABELS_BY_DATASET:m.verify_splits(root/'grouped_splits',ds)
print('GROUPED SPLITS PASS: 30 outer folds; group separation and training-only oversampling.')
