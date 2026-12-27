"""Prepare auditable, group-disjoint splits only. Does not load models or train."""
import argparse
import ast
import hashlib
import io
import json
import platform
import re
import unicodedata
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils import resample

EXPECTED_MD5 = '30951a84c7f4f4db4397290620fbe2d3'
SEED = 42

def normalized_text(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(text)).casefold()).strip()

def prepare(archive, output):
    data = archive.read_bytes()
    assert hashlib.md5(data).hexdigest() == EXPECTED_MD5, 'Archive differs from the audited release; stop for review.'
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        'status': 'split preparation only; no model training',
        'archive_md5': EXPECTED_MD5,
        'archive_sha256': hashlib.sha256(data).hexdigest(),
        'seed': SEED,
        'outer_split': 'StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)',
        'inner_split': 'first split of StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42), applied only to outer training rows',
        'validation_fraction': 'approximately 10% of outer training rows; grouping prevents an exact guarantee',
        'group_policy': 'connected components of equal normalized text; additionally equal nonempty released id for Pan',
        'normalization': 'NFKC, casefold, collapse whitespace, strip; source text and labels remain unchanged',
        'pan_id_caveat': 'Precautionary identifier grouping; id semantics and global uniqueness are unverified. This does not prove review- or application-disjoint evaluation.',
        'limits': 'Lexical near-duplicates and dependencies absent from the released metadata are not necessarily removed.',
        'selection': 'No split selected using model predictions, performance, or label-pair coverage.',
        'intended_training': 'DoRA + Compound Sparse Attention ON only; source hyperparameters retained',
        'versions': {k: version(k) for k in ['numpy', 'pandas', 'scikit-learn']},
        'python': platform.python_version(),
        'datasets': {},
    }
    audit = []
    with ZipFile(io.BytesIO(data)) as z:
        code_path = next(n for n in z.namelist() if n.endswith('Experiment_3_PEFT_FineTuning.py'))
        code = z.read(code_path).decode()
        tree = ast.parse(code)
        ns = {'pd': pd, 'np': np, 'resample': resample}
        for name in ['normalize_label', 'oversample_train']:
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<archived pure helper>', 'exec'), ns)
        manifest['original_training_source_sha256'] = hashlib.sha256(code.encode()).hexdigest()
        for ds, folder, label_column, expected_n in [
            ('f-droid', 'F-Droid', 'classification', 2841),
            ('clap', 'CLAP', 'category', 3000),
            ('pan', 'Pan', 'class', 1390),
        ]:
            path = next(n for n in z.namelist() if '/01_Datasets/'+folder+'/' in n and n.endswith(('.csv', '.xlsx')))
            payload = z.read(path)
            raw = (pd.read_csv(io.BytesIO(payload), keep_default_na=False) if path.endswith('.csv')
                   else pd.read_excel(io.BytesIO(payload), keep_default_na=False))
            assert len(raw) == expected_n
            ns['DATASET'] = ds
            frame = pd.DataFrame({'source_row_id': np.arange(len(raw)),
                                  'text': raw['review'].astype(str),
                                  'label': raw[label_column].map(ns['normalize_label'])})
            frame['normalized_text'] = frame.text.map(normalized_text)
            assert frame.normalized_text.ne('').all(), 'Empty text requires an explicit grouping policy.'
            if ds == 'pan': frame['released_id'] = raw['id'].astype(str).str.strip()
            parent = list(range(len(frame)))
            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            def union(x, y):
                x, y = find(x), find(y)
                if x != y: parent[max(x,y)] = min(x,y)
            # Transitive union is essential: same-text links can connect different ids.
            for col in ['normalized_text'] + (['released_id'] if ds == 'pan' else []):
                first = {}
                for i, value in enumerate(frame[col]):
                    if not value: continue
                    if value in first: union(i, first[value])
                    else: first[value] = i
            frame['group_id'] = [f'{ds}_g{find(i):06d}' for i in range(len(frame))]
            labels = set(frame.label)
            assert frame.label.notna().all()
            assert (frame.groupby('label').group_id.nunique() >= 10).all()
            dsdir = output / ds
            dsdir.mkdir()
            frame.to_csv(dsdir / 'source_rows_and_groups.csv', index=False)
            outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
            seen = np.zeros(len(frame), dtype=int)
            outer_fold = np.zeros(len(frame), dtype=int)
            for fold, (trainval_idx, test_idx) in enumerate(outer.split(frame.text, frame.label, frame.group_id), 1):
                trainval = frame.iloc[trainval_idx].copy()
                test = frame.iloc[test_idx].copy()
                inner = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
                it, iv = next(inner.split(trainval.text, trainval.label, trainval.group_id))
                train = trainval.iloc[it].copy()
                validation = trainval.iloc[iv].copy()
                partitions = {'train': train, 'validation': validation, 'test': test}
                pair_checks = {}
                for col in ['source_row_id', 'group_id', 'normalized_text'] + (['released_id'] if ds == 'pan' else []):
                    for left, right in [('train','validation'), ('train','test'), ('validation','test')]:
                        overlap = set(partitions[left][col]) & set(partitions[right][col])
                        if col == 'released_id': overlap.discard('')
                        assert not overlap, (ds, fold, col, left, right)
                        pair_checks[f'{col}_{left}_{right}'] = len(overlap)
                for part, rows in partitions.items():
                    assert set(rows.label) == labels, (ds, fold, part, 'class missing')
                assert sum(map(len, partitions.values())) == len(frame)
                # Archived oversampling helper is applied only AFTER group-disjoint internal validation.
                balanced = ns['oversample_train'](train, random_state=SEED+fold)
                assert set(balanced.source_row_id) <= set(train.source_row_id)
                assert balanced.groupby('label').size().nunique() == 1
                fdir = dsdir / f'fold{fold:02d}'
                fdir.mkdir()
                for part, rows in partitions.items(): rows.to_csv(fdir / (part+'.csv'), index=False)
                balanced.to_csv(fdir / 'train_oversampled.csv', index=False)
                seen[test_idx] += 1
                outer_fold[test_idx] = fold
                record = {'dataset': ds, 'fold': fold, 'train_original_n': len(train),
                          'validation_n': len(validation), 'test_n': len(test),
                          'train_oversampled_n': len(balanced),
                          'validation_fraction_of_outer_train': len(validation)/len(trainval),
                          **pair_checks}
                for part, rows in {**partitions, 'train_oversampled': balanced}.items():
                    for label in sorted(labels): record[f'{part}_class_{label}'] = int((rows.label == label).sum())
                audit.append(record)
            assert (seen == 1).all(), 'Each source row must receive exactly one OOF test prediction.'
            assigned = frame.copy()
            assigned['outer_test_fold'] = outer_fold
            assert assigned.groupby('group_id').outer_test_fold.nunique().eq(1).all()
            assigned.to_csv(dsdir / 'outer_fold_assignment.csv', index=False)
            group_sizes = frame.groupby('group_id').size()
            manifest['datasets'][ds] = {'n': len(frame), 'groups': int(frame.group_id.nunique()),
                'largest_group': int(group_sizes.max()), 'multirow_groups': int((group_sizes > 1).sum()),
                'class_counts': {str(k): int(v) for k,v in frame.label.value_counts().items()},
                'dataset_source_in_archive': path, 'dataset_sha256': hashlib.sha256(payload).hexdigest(),
                'each_source_row_tested_once': True, 'all_partition_overlap_checks_zero': True}
            print(ds, json.dumps(manifest['datasets'][ds]), flush=True)
    pd.DataFrame(audit).to_csv(output / 'split_audit.csv', index=False)
    manifest['file_sha256'] = {str(f.relative_to(output)): hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in sorted(output.rglob('*.csv'))}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('PASS: all 30 folds prepared; group/text/source-row overlap is zero across train, validation and test.')
    print('No model was loaded or trained. Output:', output.resolve())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output)
