#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
migrate_label_scope_pkls.py

Create explicit label-scope PKLs from legacy SOCTRA encoded datasets.

Legacy input files
------------------
    *_label_orig.pkl
    *_label_std.pkl

Generated output files
----------------------
    *_label_std_global.pkl
        Direct copy of the legacy *_label_std.pkl file.

    *_label_std_train_only.pkl
        Uses the train split from legacy *_label_std.pkl and the test split
        from *_label_orig.pkl. The test split from orig is aligned to the row
        order of std using id_alerta before being copied.

Purpose
-------
This script avoids recomputing expensive encodings when old global-standardized
PKLs already exist and a compatible original-label PKL is available.

The generated train-only PKL represents:
    train labels: standardized
    test labels : original

The script keeps all legacy files unchanged.
"""

import argparse
import copy
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# SOCTRA coded_data indexes
# ---------------------------------------------------------------------
IDX_X_TRAIN = 0
IDX_X_TEST = 1
IDX_Y_TRAIN = 2
IDX_Y_TEST = 3
IDX_W_TRAIN = 4
IDX_CODING_LABELS = 5
IDX_CT_DICT = 6
IDX_DF_TRAIN = 7
IDX_DF_TEST = 8
IDX_NUMS = 9
IDX_CATS = 10
IDX_BINS = 11

ID_COL = "id_alerta"

TEST_FIELDS_FROM_ORIG = [
    IDX_X_TEST,
    IDX_Y_TEST,
    IDX_DF_TEST,
]


def load_pickle(path):
    """
    Load a pickle object.

    Parameters
    ----------
    path : str or Path
        Pickle file path.

    Returns
    -------
    object
        Loaded Python object.
    """
    with open(path, "rb") as file:
        return pickle.load(file)


def save_pickle(obj, path):
    """
    Save an object to pickle.

    Parameters
    ----------
    obj : object
        Object to serialize.
    path : str or Path
        Output pickle path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as file:
        pickle.dump(obj, file, protocol=pickle.HIGHEST_PROTOCOL)


def is_coded_data(obj):
    """
    Check whether an object looks like a SOCTRA coded_data structure.

    Parameters
    ----------
    obj : object
        Loaded pickle object.

    Returns
    -------
    bool
        True if the object is a coded_data-like list.
    """
    return isinstance(obj, list) and len(obj) == 12


def get_fold_count(coded_data, index):
    """
    Infer the number of folds for one coded_data field.

    Parameters
    ----------
    coded_data : list
        SOCTRA coded_data object.
    index : int
        Field index.

    Returns
    -------
    int
        Number of folds.
    """
    item = coded_data[index]

    if isinstance(item, list):
        return len(item)

    return 1


def get_fold_item(coded_data, index, fold):
    """
    Get one fold item from a coded_data field.

    Parameters
    ----------
    coded_data : list
        SOCTRA coded_data object.
    index : int
        Field index.
    fold : int
        Fold position.

    Returns
    -------
    object
        Fold item.
    """
    item = coded_data[index]

    if isinstance(item, list):
        return item[fold]

    return item


def set_fold_item(coded_data, index, fold, value):
    """
    Set one fold item in a coded_data field.

    Parameters
    ----------
    coded_data : list
        SOCTRA coded_data object.
    index : int
        Field index.
    fold : int
        Fold position.
    value : object
        New fold value.
    """
    if isinstance(coded_data[index], list):
        coded_data[index][fold] = value
    else:
        coded_data[index] = value


def get_feature_labels(coded_data, fold):
    """
    Extract feature labels for one fold.

    Parameters
    ----------
    coded_data : list
        SOCTRA coded_data object.
    fold : int
        Fold position.

    Returns
    -------
    list
        Feature labels.
    """
    labels = coded_data[IDX_CODING_LABELS]

    if isinstance(labels, list) and labels and isinstance(labels[0], list):
        return list(labels[fold])

    return list(labels)


def matrix_shape(x):
    """
    Return the shape of a matrix-like object.

    Parameters
    ----------
    x : object
        Matrix-like object.

    Returns
    -------
    tuple
        Matrix shape.
    """
    if not hasattr(x, "shape"):
        raise TypeError(f"Object has no shape attribute: {type(x)}")

    return x.shape


def validate_dataframe(df, name):
    """
    Validate a dataframe used for split alignment.

    Parameters
    ----------
    df : object
        Dataframe to validate.
    name : str
        Name used in error messages.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} is not a pandas DataFrame: {type(df)}")

    if ID_COL not in df.columns:
        raise ValueError(f"{name} does not contain '{ID_COL}'")

    duplicated = int(df[ID_COL].duplicated().sum())

    if duplicated > 0:
        raise ValueError(f"{name} contains duplicated '{ID_COL}' values: {duplicated}")


def get_split_df(coded_data, df_index, fold):
    """
    Return one split dataframe from coded_data.

    Parameters
    ----------
    coded_data : list
        SOCTRA coded_data object.
    df_index : int
        Dataframe field index.
    fold : int
        Fold position.

    Returns
    -------
    pandas.DataFrame
        Split dataframe.
    """
    df = get_fold_item(coded_data, df_index, fold)
    validate_dataframe(df, f"df index {df_index}, fold {fold}")

    return df


def get_ids(coded_data, df_index, fold):
    """
    Extract id_alerta values for one split.

    Parameters
    ----------
    coded_data : list
        SOCTRA coded_data object.
    df_index : int
        Dataframe field index.
    fold : int
        Fold position.

    Returns
    -------
    list
        id_alerta values as strings.
    """
    df = get_split_df(coded_data, df_index, fold)

    return df[ID_COL].astype(str).tolist()


def validate_same_feature_labels(orig_data, std_data, fold):
    """
    Validate that orig and std use the same encoded feature layout.

    Parameters
    ----------
    orig_data : list
        Original-label coded_data.
    std_data : list
        Standardized-label coded_data.
    fold : int
        Fold position.
    """
    orig_labels = get_feature_labels(orig_data, fold)
    std_labels = get_feature_labels(std_data, fold)

    if orig_labels != std_labels:
        orig_set = set(orig_labels)
        std_set = set(std_labels)

        only_orig = len(orig_set - std_set)
        only_std = len(std_set - orig_set)

        raise ValueError(
            "Feature label mismatch in fold "
            f"{fold}. Refusing to mix PKLs with different encodings. "
            f"n_orig={len(orig_labels)}, n_std={len(std_labels)}, "
            f"only_orig={only_orig}, only_std={only_std}"
        )


def validate_same_shapes(orig_data, std_data, fold):
    """
    Validate train/test matrix shapes between orig and std.

    Parameters
    ----------
    orig_data : list
        Original-label coded_data.
    std_data : list
        Standardized-label coded_data.
    fold : int
        Fold position.
    """
    for index in [IDX_X_TRAIN, IDX_X_TEST]:
        orig_shape = matrix_shape(get_fold_item(orig_data, index, fold))
        std_shape = matrix_shape(get_fold_item(std_data, index, fold))

        if orig_shape != std_shape:
            raise ValueError(
                f"X shape mismatch at index {index}, fold {fold}: "
                f"orig={orig_shape}, std={std_shape}"
            )


def validate_split_sets(orig_data, std_data, fold, split_name, df_index):
    """
    Validate that orig and std contain the same samples in a split.

    The order is allowed to differ. Later, copied fields are aligned using
    id_alerta.

    Parameters
    ----------
    orig_data : list
        Original-label coded_data.
    std_data : list
        Standardized-label coded_data.
    fold : int
        Fold position.
    split_name : str
        Split name used in messages.
    df_index : int
        Dataframe split index.

    Returns
    -------
    dict
        Split comparison summary.
    """
    orig_ids = get_ids(orig_data, df_index, fold)
    std_ids = get_ids(std_data, df_index, fold)

    orig_set = set(orig_ids)
    std_set = set(std_ids)

    only_orig = orig_set - std_set
    only_std = std_set - orig_set

    if only_orig or only_std:
        raise ValueError(
            f"{split_name} split set mismatch in fold {fold}. "
            f"only_orig={len(only_orig)}, only_std={len(only_std)}. "
            "Refusing to mix PKLs."
        )

    positional_mismatch = sum(
        orig_id != std_id for orig_id, std_id in zip(orig_ids, std_ids)
    )

    return {
        "n_orig": len(orig_ids),
        "n_std": len(std_ids),
        "same_order": orig_ids == std_ids,
        "positional_mismatch": positional_mismatch,
    }


def validate_compatible_pair(orig_data, std_data, orig_path, std_path):
    """
    Validate that original and standardized PKLs can be safely combined.

    The validation requires:
    - coded_data-like list structure,
    - same fold count,
    - same encoded feature layout,
    - same X train/test shapes,
    - same train/test id_alerta sets.

    The row order may differ. If so, test fields copied from orig are aligned
    to the std order during output construction.

    Parameters
    ----------
    orig_data : list
        Original-label coded_data.
    std_data : list
        Standardized-label coded_data.
    orig_path : Path
        Original PKL path.
    std_path : Path
        Standardized PKL path.

    Returns
    -------
    list
        Per-fold split summaries.
    """
    if not is_coded_data(orig_data):
        raise ValueError(f"Not coded_data len=12: {orig_path}")

    if not is_coded_data(std_data):
        raise ValueError(f"Not coded_data len=12: {std_path}")

    n_folds_orig = get_fold_count(orig_data, IDX_X_TRAIN)
    n_folds_std = get_fold_count(std_data, IDX_X_TRAIN)

    if n_folds_orig != n_folds_std:
        raise ValueError(
            f"Fold count mismatch: orig={n_folds_orig}, std={n_folds_std}"
        )

    summaries = []

    for fold in range(n_folds_orig):
        validate_same_feature_labels(orig_data, std_data, fold)
        validate_same_shapes(orig_data, std_data, fold)

        train_summary = validate_split_sets(
            orig_data=orig_data,
            std_data=std_data,
            fold=fold,
            split_name="train",
            df_index=IDX_DF_TRAIN,
        )
        test_summary = validate_split_sets(
            orig_data=orig_data,
            std_data=std_data,
            fold=fold,
            split_name="test",
            df_index=IDX_DF_TEST,
        )

        summaries.append(
            {
                "fold": fold,
                "train": train_summary,
                "test": test_summary,
            }
        )

    return summaries


def summarize_label_differences(orig_data, std_data):
    """
    Print label differences between original and standardized PKLs.

    Parameters
    ----------
    orig_data : list
        Original-label coded_data.
    std_data : list
        Standardized-label coded_data.
    """
    n_folds = get_fold_count(orig_data, IDX_X_TRAIN)

    for fold in range(n_folds):
        y_train_orig = get_fold_item(orig_data, IDX_Y_TRAIN, fold)
        y_train_std = get_fold_item(std_data, IDX_Y_TRAIN, fold)
        y_test_orig = get_fold_item(orig_data, IDX_Y_TEST, fold)
        y_test_std = get_fold_item(std_data, IDX_Y_TEST, fold)

        train_diff = int((np.asarray(y_train_orig) != np.asarray(y_train_std)).sum())
        test_diff = int((np.asarray(y_test_orig) != np.asarray(y_test_std)).sum())

        print(
            f"    fold {fold}: "
            f"train label diffs orig/std={train_diff} | "
            f"test label diffs orig/std={test_diff}"
        )


def print_split_summaries(summaries):
    """
    Print split compatibility summaries.

    Parameters
    ----------
    summaries : list
        Per-fold summaries returned by validate_compatible_pair.
    """
    for summary in summaries:
        fold = summary["fold"]
        train = summary["train"]
        test = summary["test"]

        print(
            f"    fold {fold}: "
            f"train same_order={train['same_order']} "
            f"pos_mismatch={train['positional_mismatch']} | "
            f"test same_order={test['same_order']} "
            f"pos_mismatch={test['positional_mismatch']}"
        )


def build_permutation_by_id(source_ids, target_ids):
    """
    Build a row permutation from source order to target order using id_alerta.

    Parameters
    ----------
    source_ids : list
        id_alerta values in source order.
    target_ids : list
        id_alerta values in target order.

    Returns
    -------
    list
        Integer positions that reorder source into target order.
    """
    if set(source_ids) != set(target_ids):
        raise ValueError("Cannot align split because id_alerta sets differ.")

    source_pos_by_id = {
        id_value: position for position, id_value in enumerate(source_ids)
    }

    return [source_pos_by_id[id_value] for id_value in target_ids]


def apply_row_permutation(value, permutation):
    """
    Apply a row permutation to a matrix, array, series or dataframe.

    Parameters
    ----------
    value : object
        Object to reorder.
    permutation : list
        Row positions.

    Returns
    -------
    object
        Reordered object.
    """
    if isinstance(value, pd.DataFrame):
        return value.iloc[permutation].reset_index(drop=True)

    if isinstance(value, pd.Series):
        return value.iloc[permutation].reset_index(drop=True)

    return value[permutation]


def align_split_item_to_reference(
    source_data,
    source_df_index,
    target_data,
    target_df_index,
    value_index,
    fold,
):
    """
    Align one split field from source_data to target_data row order.

    The alignment is performed using id_alerta. This is required when orig and
    std contain the same split samples but in a different row order.

    Parameters
    ----------
    source_data : list
        coded_data object providing the values to copy.
    source_df_index : int
        Dataframe index in source_data, usually IDX_DF_TRAIN or IDX_DF_TEST.
    target_data : list
        coded_data object defining the desired row order.
    target_df_index : int
        Dataframe index in target_data, usually IDX_DF_TRAIN or IDX_DF_TEST.
    value_index : int
        Field index to align, for example IDX_X_TEST, IDX_Y_TEST or IDX_DF_TEST.
    fold : int
        Fold position.

    Returns
    -------
    object
        Aligned value.
    """
    source_ids = get_ids(source_data, source_df_index, fold)
    target_ids = get_ids(target_data, target_df_index, fold)

    permutation = build_permutation_by_id(source_ids, target_ids)
    value = get_fold_item(source_data, value_index, fold)

    return apply_row_permutation(value, permutation)


def create_train_only_data(orig_data, std_data):
    """
    Create a train-only standardized coded_data object.

    The output starts from the standardized PKL, preserving:
    - standardized training labels,
    - training matrices,
    - encoders and feature metadata.

    Then the test split is replaced using the original-label PKL aligned to the
    std test order. This restores original test labels while keeping the encoded
    test matrix consistent with the std row order.

    Parameters
    ----------
    orig_data : list
        Original-label coded_data.
    std_data : list
        Standardized-label coded_data.

    Returns
    -------
    list
        New coded_data object.
    """
    output_data = copy.deepcopy(std_data)
    n_folds = get_fold_count(std_data, IDX_X_TRAIN)

    for fold in range(n_folds):
        for index in TEST_FIELDS_FROM_ORIG:
            value = align_split_item_to_reference(
                source_data=orig_data,
                source_df_index=IDX_DF_TEST,
                target_data=std_data,
                target_df_index=IDX_DF_TEST,
                value_index=index,
                fold=fold,
            )
            set_fold_item(output_data, index, fold, copy.deepcopy(value))

    return output_data


def create_global_copy(std_path, global_path, dry_run, overwrite):
    """
    Create the explicit std_global file from the legacy std file.

    Parameters
    ----------
    std_path : Path
        Legacy standardized PKL.
    global_path : Path
        New explicit global-standardized PKL.
    dry_run : bool
        If True, do not write files.
    overwrite : bool
        If True, overwrite existing output.
    """
    if global_path.exists() and not overwrite:
        print(f"  exists, skip global copy: {global_path.name}")
        return

    if dry_run:
        print(f"  dry-run global copy: {std_path.name} -> {global_path.name}")
        return

    shutil.copy2(std_path, global_path)
    print(f"  wrote global copy: {global_path.name}")


def process_train_only_pair(orig_path, std_path, train_only_path, dry_run, overwrite):
    """
    Process one orig/std legacy PKL pair and create train-only output.

    Parameters
    ----------
    orig_path : Path
        Original-label PKL path.
    std_path : Path
        Legacy standardized-label PKL path.
    train_only_path : Path
        Output train-only PKL path.
    dry_run : bool
        If True, do not write files.
    overwrite : bool
        If True, overwrite existing output.
    """
    print("")
    print(f"orig       : {orig_path}")
    print(f"std legacy : {std_path}")
    print(f"train-only : {train_only_path}")

    if train_only_path.exists() and not overwrite:
        print(f"  exists, skip train-only: {train_only_path.name}")
        return

    print("  loading PKLs...")
    orig_data = load_pickle(orig_path)
    std_data = load_pickle(std_path)

    print("  validating compatibility...")
    summaries = validate_compatible_pair(
        orig_data=orig_data,
        std_data=std_data,
        orig_path=orig_path,
        std_path=std_path,
    )

    print_split_summaries(summaries)
    summarize_label_differences(orig_data, std_data)

    if dry_run:
        print(f"  dry-run train-only output: {train_only_path.name}")
        return

    output_data = create_train_only_data(orig_data, std_data)
    save_pickle(output_data, train_only_path)
    print(f"  wrote train-only PKL: {train_only_path.name}")


def find_legacy_std_files(encoding_dir):
    """
    Find base legacy standardized PKLs.

    The migration only uses canonical PKLs without suffixes such as .marce,
    .fran or .bak. Historical comparison/debug files are ignored.

    Parameters
    ----------
    encoding_dir : Path
        Directory containing encoded PKLs.

    Returns
    -------
    list
        Sorted list of canonical legacy *_label_std.pkl files.
    """
    paths = []

    ignored_name_fragments = [
        "_label_std_global",
        "_label_std_train_only",
        "tram+proj+soc",
    ]

    ignored_suffixes = [
        ".marce",
        ".fran",
        ".bak",
    ]

    for path in sorted(encoding_dir.glob("*_label_std.pkl")):
        name = path.name

        if any(fragment in name for fragment in ignored_name_fragments):
            continue

        if any(str(path).endswith(suffix) for suffix in ignored_suffixes):
            continue

        paths.append(path)

    return paths


def run_migration(encoding_dir, dry_run, overwrite):
    """
    Run the PKL migration over all canonical legacy standardized files.

    The global-standardized PKL is created as a direct copy of the legacy
    standardized PKL. The train-only PKL is created only when a compatible
    original-label PKL exists.

    Parameters
    ----------
    encoding_dir : str or Path
        Directory containing encoded PKLs.
    dry_run : bool
        If True, do not write files.
    overwrite : bool
        If True, overwrite existing outputs.
    """
    encoding_dir = Path(encoding_dir).expanduser().resolve()

    if not encoding_dir.exists():
        raise FileNotFoundError(f"Encoding directory not found: {encoding_dir}")

    std_files = find_legacy_std_files(encoding_dir)

    if not std_files:
        print(f"No canonical legacy *_label_std.pkl files found in {encoding_dir}")
        return

    print(f"Encoding directory: {encoding_dir}")
    print(f"Canonical legacy std files found: {len(std_files)}")

    for std_path in std_files:
        global_path = Path(str(std_path).replace("_label_std.pkl", "_label_std_global.pkl"))
        train_only_path = Path(str(std_path).replace("_label_std.pkl", "_label_std_train_only.pkl"))
        orig_path = Path(str(std_path).replace("_label_std.pkl", "_label_orig.pkl"))

        print("\n" + "=" * 100)
        print(f"std legacy : {std_path}")
        print(f"std global : {global_path}")
        print(f"train-only : {train_only_path}")

        create_global_copy(
            std_path=std_path,
            global_path=global_path,
            dry_run=dry_run,
            overwrite=overwrite,
        )

        if not orig_path.exists():
            print(f"  missing canonical orig pair, skip train-only: {orig_path.name}")
            continue

        try:
            process_train_only_pair(
                orig_path=orig_path,
                std_path=std_path,
                train_only_path=train_only_path,
                dry_run=dry_run,
                overwrite=overwrite,
            )
        except Exception as exc:
            print(f"  ERROR, skip train-only pair: {exc}")
            continue


parser = argparse.ArgumentParser(
    description=(
        "Create explicit std_global and std_train_only PKLs from legacy "
        "SOCTRA encodings."
    )
)
parser.add_argument(
    "--encoding-dir",
    default="models/uc3m_model/encoding",
    help="Directory containing coded_data PKLs.",
)
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Validate and report actions without writing output files.",
)
parser.add_argument(
    "--overwrite",
    action="store_true",
    help="Overwrite existing *_label_std_global.pkl and *_label_std_train_only.pkl files.",
)

args = parser.parse_args()

run_migration(
    encoding_dir=args.encoding_dir,
    dry_run=args.dry_run,
    overwrite=args.overwrite,
)