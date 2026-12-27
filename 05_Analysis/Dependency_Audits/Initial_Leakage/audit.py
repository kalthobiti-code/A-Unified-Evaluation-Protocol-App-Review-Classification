import ast
import argparse
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.utils import resample

parser = argparse.ArgumentParser(description='Audit stored UEP predictions and reconstruct published split procedures; no training is performed.')
parser.add_argument('--archive', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
ARCHIVE = args.archive.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
z = ZipFile(ARCHIVE)
names = z.namelist()
code_name = next(n for n in names if n.endswith('Experiment_3_PEFT_FineTuning.py'))
source = z.read(code_name).decode()
tree = ast.parse(source)
ns = {'pd': pd, 'np': np, 'resample': resample}
for name in ('normalize_label', 'oversample_train'):
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<archived pure helper>', 'exec'), ns)

def read(name):
    data = io.BytesIO(z.read(name))
    return pd.read_csv(data, keep_default_na=False) if name.endswith('.csv') else pd.read_excel(data, keep_default_na=False)

def normal(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).casefold()).strip()

report = {'archive': str(ARCHIVE), 'md5': hashlib.md5(ARCHIVE.read_bytes()).hexdigest(),
          'sha256': hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(), 'datasets': {}}
pair_records = []
fold_records = []
pan_group_records = []
for ds, sub, label_col in [('clap', 'CLAP', 'category'), ('f-droid', 'F-Droid', 'classification'), ('pan', 'Pan', 'class')]:
    file = next(n for n in names if '/01_Datasets/' + sub + '/' in n and n.endswith(('.csv', '.xlsx')))
    raw = read(file)
    ns['DATASET'] = ds
    df = pd.DataFrame({'text': raw.review.astype(str).fillna(''),
                       'label': raw[label_col].apply(ns['normalize_label'])})
    assert df.text.notna().all() and df.label.notna().all()
    splits = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(df.text, df.label))
    folds = np.zeros(len(df), dtype=int)
    for fold, (tr, te) in enumerate(splits, 1):
        folds[te] = fold
    norm = df.text.map(normal)
    exact_counts = df.text.value_counts()
    normal_counts = norm.value_counts()
    rows = []
    for fold, (tr, te) in enumerate(splits, 1):
        outer = df.iloc[tr].reset_index(drop=True)
        it, iv = next(StratifiedShuffleSplit(n_splits=1, test_size=.1, random_state=42).split(outer.text, outer.label))
        base_train, val = outer.iloc[it].copy(), outer.iloc[iv].copy()
        train = ns['oversample_train'](base_train, random_state=42 + fold)
        train_ids, val_ids = set(tr[it]), set(tr[iv])
        assert not train_ids & val_ids and not (train_ids | val_ids) & set(te)
        outer_exact = df.iloc[te].text.isin(set(df.iloc[tr].text))
        inner_exact = df.iloc[te].text.isin(set(base_train.text))
        norm_overlap = norm.iloc[te].isin(set(norm.iloc[tr]))
        record = dict(dataset=ds, fold=fold, train_original=len(tr), train_before_oversampling=len(it),
                      validation=len(iv), train_after_oversampling=len(train), test=len(te),
                      test_exact_overlap_outer_train=int(outer_exact.sum()),
                      test_exact_overlap_gradient_train=int(inner_exact.sum()),
                      test_normalized_overlap_outer_train=int(norm_overlap.sum()),
                      source_row_overlap_train_val=0, source_row_overlap_train_test=0)
        if ds == 'pan':
            record['test_id_overlap_outer_train'] = int(raw.id.iloc[te].isin(set(raw.id.iloc[tr])).sum())
        rows.append(record)
    # Verify reconstructed held-out rows against stored outputs for every method.
    pred_paths = [n for n in names if '/04_PEFT/outputs/' in n and n.endswith('all_folds_predictions.xlsx') and f'_{ds}/' in n]
    pred_checks = []
    for file_pred in pred_paths:
        pred = read(file_pred)
        good = len(pred) == len(df)
        for fold, (_, te) in enumerate(splits, 1):
            group = pred[pred.fold == fold]
            good &= list(zip(group.text, group.true_label)) == list(zip(df.iloc[te].text, df.iloc[te].label))
        summary = read(file_pred.replace('all_folds_predictions.xlsx', 'all_folds_summary.xlsx'))
        size_good = all(int(summary.loc[summary.fold == r['fold'], 'train_size_oversampled'].iloc[0]) == r['train_after_oversampling']
                        and int(summary.loc[summary.fold == r['fold'], 'val_size_original'].iloc[0]) == r['validation']
                        and int(summary.loc[summary.fold == r['fold'], 'test_size'].iloc[0]) == r['test'] for r in rows)
        pred_checks.append({'file': file_pred, 'test_rows_and_labels_match': bool(good), 'reported_sizes_match_reconstruction': size_good})
    assert len(pred_checks) == 4
    # Verify archived rerun CSVs independently, rather than treating reconstruction as saved evidence.
    saved = []
    if ds == 'f-droid':
        prefix = next(n.rsplit('/', 1)[0] + '/' for n in names if n.endswith('/fold1_train_actual_after_val_split.csv'))
        for fold, (tr, te) in enumerate(splits, 1):
            outer = df.iloc[tr].reset_index(drop=True)
            it, iv = next(StratifiedShuffleSplit(n_splits=1, test_size=.1, random_state=42).split(outer.text, outer.label))
            expected = {'train_original': outer, 'test': df.iloc[te], 'validation': outer.iloc[iv],
                        'train_actual_after_val_split': ns['oversample_train'](outer.iloc[it].reset_index(drop=True), random_state=42 + fold)}
            for kind, exp in expected.items():
                csv_name = prefix + f'fold{fold}_{kind}.csv'
                stored = read(csv_name)
                match = list(zip(stored.text, stored.label)) == list(zip(exp.text, exp.label))
                saved.append({'file': csv_name, 'matches_reconstructed_order': match})
    # Lexical screening only: character 3-5 gram TF-IDF cosine >= .90, distinct
    # normalized strings of >=20 characters. This is not semantic equivalence.
    uniq = norm.drop_duplicates().tolist()
    X = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), lowercase=False, dtype=np.float32).fit_transform(uniq)
    S = (X @ X.T).tocoo()
    index_by_text = {}
    for i, text in enumerate(norm):
        index_by_text.setdefault(text, []).append(i)
    cross_near_test = set()
    near_pairs = []
    for i, j, sim in zip(S.row, S.col, S.data):
        if i >= j or sim < .9 or min(len(uniq[i]), len(uniq[j])) < 20:
            continue
        left, right = index_by_text[uniq[i]], index_by_text[uniq[j]]
        cross = any(folds[a] != folds[b] for a in left for b in right)
        for a in left:
            if any(folds[a] != folds[b] for b in right): cross_near_test.add(a)
        for b in right:
            if any(folds[a] != folds[b] for a in left): cross_near_test.add(b)
        rec = {'dataset': ds, 'cosine': float(sim), 'cross_fold': cross,
               'rows_a_zero_based': left, 'rows_b_zero_based': right,
               'text_a': df.text.iloc[left[0]], 'text_b': df.text.iloc[right[0]]}
        near_pairs.append(rec)
        pair_records.append(rec)
    info = {'file': file, 'n': len(df), 'columns': raw.columns.tolist(),
            'class_counts': df.label.value_counts().to_dict(),
            'exact_duplicate_text_groups': int((exact_counts > 1).sum()),
            'exact_duplicate_rows_all_members': int(exact_counts[exact_counts > 1].sum()),
            'exact_duplicate_excess_rows': int(len(df) - len(exact_counts)),
            'normalized_duplicate_groups': int((normal_counts > 1).sum()),
            'normalized_duplicate_rows_all_members': int(normal_counts[normal_counts > 1].sum()),
            'test_rows_exact_outer_train_overlap': sum(r['test_exact_overlap_outer_train'] for r in rows),
            'test_rows_exact_gradient_train_overlap': sum(r['test_exact_overlap_gradient_train'] for r in rows),
            'test_rows_normalized_outer_train_overlap': sum(r['test_normalized_overlap_outer_train'] for r in rows),
            'near_distinct_normalized_text_pairs': len(near_pairs),
            'near_cross_fold_pairs': sum(r['cross_fold'] for r in near_pairs),
            'test_rows_near_other_fold': len(cross_near_test),
            'stored_prediction_checks': pred_checks, 'archived_rerun_fold_checks': saved}
    if ds == 'pan':
        id_counts = raw.id.value_counts()
        shared_groups = 0
        all_members = 0
        for identifier, idx in raw.groupby('id').groups.items():
            if len(idx) > 1:
                across = len(set(folds[idx])) > 1
                shared_groups += int(across)
                all_members += len(idx)
                pan_group_records.append({'id': int(identifier), 'size': len(idx),
                    'folds': sorted(set(int(folds[k]) for k in idx)),
                    'texts': raw.review.loc[idx].tolist(), 'class_labels': raw['class'].loc[idx].tolist()})
        info['id_provenance'] = {'unique_ids': int(raw.id.nunique()), 'repeated_id_groups': int((id_counts > 1).sum()),
            'rows_in_repeated_id_groups': all_members, 'repeated_id_groups_spanning_folds': shared_groups,
            'test_rows_whose_id_appears_in_outer_train': sum(r['test_id_overlap_outer_train'] for r in rows),
            'interpretation': 'The meaning and global uniqueness of id must be verified against the original source; no assumption that these are review IDs.'}
    report['datasets'][ds] = info
    fold_records.extend(rows)

(OUT / 'audit_results.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
(OUT / 'near_duplicate_candidates.json').write_text(json.dumps(pair_records, indent=2, ensure_ascii=False))
(OUT / 'pan_repeated_id_groups.json').write_text(json.dumps(pan_group_records, indent=2, ensure_ascii=False))
pd.DataFrame(fold_records).to_csv(OUT / 'fold_audit.csv', index=False)
for ds, info in report['datasets'].items():
    print(ds, json.dumps({k:v for k,v in info.items() if k not in ['stored_prediction_checks','archived_rerun_fold_checks']}, ensure_ascii=False))
    print('PREDICTION CHECKS', [c['test_rows_and_labels_match'] for c in info['stored_prediction_checks']],
          'SIZE CHECKS', [c['reported_sizes_match_reconstruction'] for c in info['stored_prediction_checks']])
    if info['archived_rerun_fold_checks']:
        print('RERUN SAVED FOLD CHECKS', Counter(c['matches_reconstructed_order'] for c in info['archived_rerun_fold_checks']))
print('PAN GROUP EXAMPLES', json.dumps(pan_group_records[:3],ensure_ascii=False))
