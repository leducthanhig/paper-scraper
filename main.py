import os
import json
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from glob import glob

import numpy as np
import pandas as pd

from src.parser import HierarchicalParser
from src.feature_extractor import TextFeatureExtractor
from src.model import Matcher
from src.utils import (
    setup_logging,
    find_main_file,
    print_progress,
    deduplicate_trees,
    Node,
    load_tree,
    save_merged_trees,
    load_bib_entries,
    load_ref_entries,
    create_ml_data_files,
    automatic_bib_matching,
    load_ml_data,
)
from src.scraper import scrape_papers

logger = setup_logging()


def parse_tex_source(versioned_pub_id: str, file_name: str, root_dir='data', cur_idx=0, total=1, quiet=False, overwrite=False):
    """Parse LaTeX source and export hierarchy and references."""
    pub_dir = os.path.join(root_dir, versioned_pub_id[:-2])
    dir_path = os.path.join(pub_dir, 'tex', versioned_pub_id)
    file_path = os.path.join(dir_path, file_name)
    if not overwrite \
        and os.path.exists(os.path.join(pub_dir, 'hierarchy.json')) \
        and os.path.exists(os.path.join(pub_dir, 'refs.bib')):
        if not quiet:
            logger.info(f"Skipping processing of {versioned_pub_id} (outputs exist)")
        return
    print_progress(cur_idx, total, f"Processing {versioned_pub_id}...")

    parser = HierarchicalParser()
    parser.set_element_id_prefix(versioned_pub_id)
    hierarchy = parser.parse(file_path, dir_path)
    output_file = os.path.join(pub_dir, f'hierarchy_{versioned_pub_id[-2:]}.json')
    json.dump(hierarchy, open(output_file, 'w'), indent=2, ensure_ascii=False)

    refs = parser.export_references()
    bib_content = HierarchicalParser.convert_refs_to_bibtex(refs)
    bibtex_file = os.path.join(pub_dir, f'refs_{versioned_pub_id[-2:]}.bib')
    with open(bibtex_file, 'w', encoding='utf-8') as ref_f:
        ref_f.write(bib_content)


def deduplicate_references(dir_path: str, cur_idx=0, total=1, quiet=False, overwrite=False):
    """Deduplicate entries in a .bib file."""
    output_path = os.path.join(dir_path, 'refs.bib')
    if not overwrite and os.path.exists(output_path):
        if not quiet:
            logger.info(f"Skipping deduplication in {os.path.basename(dir_path)} (output exists)")
        return
    print_progress(cur_idx, total, f"Deduplicating reference entries in {os.path.basename(dir_path)}...")

    unique_refs = []

    # Load all versioned .bib files and deduplicate within each file
    file_paths = glob(os.path.join(dir_path, 'refs_v*.bib'))
    for file_path in file_paths:
        try:
            refs = HierarchicalParser.parse_bib_file(file_path)
            # Deduplicate within the file
            unique_refs.extend({ref['id']: ref for ref in refs}.values())
        except Exception as e:
            if not quiet:
                logger.error(f"Could not deduplicate {file_path}", exc_info=e)
            continue

    # Deduplicate across versions
    if len(file_paths) > 1:
        refs_dict: dict[str, dict] = {}
        for ref in unique_refs:
            refs_dict.setdefault(ref['id'], {}).update(ref)
        unique_refs = list(refs_dict.values())

    # Save deduplicated .bib file
    bib_content = HierarchicalParser.convert_refs_to_bibtex(unique_refs)
    with open(output_path, 'w', encoding='utf-8') as ref_f:
        ref_f.write(bib_content)

    # Cleanup: remove versioned .bib files
    for file_path in file_paths:
        try:
            os.remove(file_path)
        except Exception as e:
            if not quiet:
                logger.error(f"Could not remove file {file_path}", exc_info=e)
            continue


def deduplicate_version_contents(dir_path: str, cur_idx=0, total=1, quiet=False, overwrite=False):
    """Deduplicate hierarchical trees across versions."""
    output_path = os.path.join(dir_path, 'hierarchy.json')
    if not overwrite and os.path.exists(output_path):
        if not quiet:
            logger.info(f"Skipping deduplication in {os.path.basename(dir_path)} (output exists)")
        return
    print_progress(cur_idx, total, f"Deduplicating hierarchical trees in {os.path.basename(dir_path)}...")

    tree_roots: list[Node] = []

    # Load all versioned hierarchy files
    file_paths = glob(os.path.join(dir_path, 'hierarchy_v*.json'))
    for file_path in file_paths:
        try:
            tree_root = load_tree(file_path)
            if tree_root:
                tree_roots.append(tree_root)
        except Exception as e:
            if not quiet:
                logger.error(f"Could not load tree from {file_path}", exc_info=e)
            continue

    # Deduplicate trees if there are multiple versions
    if len(tree_roots) > 1:
        deduplicate_trees(tree_roots)

    # Save merged tree
    save_merged_trees(tree_roots, output_path)

    # Cleanup: remove versioned hierarchy files
    for file_path in file_paths:
        try:
            os.remove(file_path)
        except Exception as e:
            if not quiet:
                logger.error(f"Could not remove file {file_path}", exc_info=e)
            continue


def hierarchical_parsing_pipeline(root_dir='data', pub_ids: list[str] | None = None, max_workers=multiprocessing.cpu_count(), quiet=False, overwrite=False):
    """Hierarchical parsing pipeline for all LaTeX files in the dataset."""
    HierarchicalParser.set_quiet(quiet)

    # Stage 0: Find main LaTeX files in all directories
    logger.info("Detecting main LaTeX files...")
    main_files: dict[str, str] = {}
    if pub_ids:
        dir_paths = sorted([d
                            for pub_id in pub_ids
                            for d in glob(os.path.join(root_dir, pub_id, 'tex', '*'))])
    else:
        dir_paths = sorted(glob(os.path.join(root_dir, '*', 'tex', '*')))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(find_main_file, dir_name, quiet) for dir_name in dir_paths]
        for dir_name, future in zip(dir_paths, futures):
            res = future.result()
            if res:
                k = os.path.basename(dir_name)
                main_files[k] = os.path.basename(res)
    logger.info(f"Found {len(main_files)} main files in {len(dir_paths)} directories.")

    # Stage 1: Parse LaTeX sources
    if not pub_ids:
        pub_ids = list(set(k[:-2] for k in main_files))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        total = len(main_files)
        futures = [
            executor.submit(parse_tex_source, k, main_files[k], root_dir, i, total, quiet, overwrite)
            for i, k in enumerate(main_files)
        ]

        n_err = 0
        keys = list(main_files.keys())
        for i, future in enumerate(futures):
            try:
                future.result()
            except Exception as e:
                if not quiet:
                    logger.error(f"Failed to process {keys[i]}", exc_info=e)
                n_err += 1
        logger.info(f"Succeeded processing of {len(main_files) - n_err} over {len(main_files)} versions of publications.")

    # Stage 2.1: Deduplicate references in each publication directory
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        total = len(pub_ids)
        futures = [
            executor.submit(deduplicate_references, os.path.join(root_dir, pub), i, total, quiet, overwrite)
            for i, pub in enumerate(pub_ids)
        ]

        n_err = 0
        for i, future in enumerate(futures):
            try:
                future.result()
            except Exception as e:
                if not quiet:
                    logger.error(f"Failed to deduplicate references of {pub_ids[i]}", exc_info=e)
                n_err += 1
        logger.info(f"Succeeded reference deduplication of {len(pub_ids) - n_err} over {len(pub_ids)} publications.")

    # Stage 2.2: Deduplicate hierarchical trees in each publication directory
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        total = len(pub_ids)
        futures = [
            executor.submit(deduplicate_version_contents, os.path.join(root_dir, pub), i, total, quiet, overwrite)
            for i, pub in enumerate(pub_ids)
        ]

        n_err = 0
        for i, future in enumerate(futures):
            try:
                future.result()
            except Exception as e:
                if not quiet:
                    logger.error(f"Failed to deduplicate trees of {pub_ids[i]}", exc_info=e)
                n_err += 1
        logger.info(f"Succeeded tree deduplication of {len(pub_ids) - n_err} over {len(pub_ids)} publications.")

    logger.info("Hierarchical parsing pipeline completed.")


def label_bibliography_entries(dir_path: str, cur_idx=0, total=1, quiet=False, overwrite=False):
    """Label bibliography entries with automatic matching."""
    output_file = os.path.join(dir_path, 'pred.json')
    data = json.load(open(output_file))
    if not overwrite and data.get('groundtruth'):
        if not quiet:
            logger.info(f"Skipping automatic labeling in {os.path.basename(dir_path)} (groundtruth exists)")
        return
    print_progress(cur_idx, total, f"Automatic labeling bibliography entries in {os.path.basename(dir_path)}...")

    # Load bibliography and reference entries
    bib_entries = load_bib_entries(dir_path)
    ref_entries = load_ref_entries(dir_path)
    if not bib_entries or not ref_entries:
        return

    # Perform automatic matching
    matches = automatic_bib_matching(bib_entries, ref_entries)

    # Save matches to pred.json
    if matches:
        data['groundtruth'] = matches
        json.dump(data, open(output_file, 'w'), indent=2)
    elif not quiet:
        logger.warning(f"No matches found in {os.path.basename(dir_path)}")


def automatic_labeling(root_dir='data', pub_ids: list[str] | None = None, max_workers=multiprocessing.cpu_count(), quiet=False, overwrite=False):
    """Automatic labeling of bibliography entries for all publications."""
    if pub_ids:
        selected_files = [os.path.join(root_dir, pub_id, 'pred.json') for pub_id in pub_ids]
        selected_files = [f for f in selected_files if os.path.exists(f)]
    else:
        selected_files = glob(os.path.join(root_dir, '*', 'pred.json'))
        pub_ids = [file.split(os.sep)[-2] for file in selected_files]
    if not selected_files:
        logger.warning("No pred.json files found for automatic labeling. "
                       "Please ensure that the hierarchical parsing pipeline has been run "
                       "and that pred.json files are present in the publication directories.")
        return

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        total = len(pub_ids)
        futures = [
            executor.submit(label_bibliography_entries, os.path.join(root_dir, pub), i, total, quiet, overwrite)
            for i, pub in enumerate(pub_ids)
        ]

        n_err = 0
        for i, future in enumerate(futures):
            try:
                future.result()
            except Exception as e:
                if not quiet:
                    logger.error(f"Failed to label {pub_ids[i]}", exc_info=e)
                n_err += 1
        logger.info(f"Succeeded automatic labeling of {len(pub_ids) - n_err} over {len(pub_ids)} publications.")


def compute_pair_features(dir_path: str, cur_idx=0, total=1):
    """Compute pair features and labels for bibliography-reference pairs."""
    pub_id = os.path.basename(dir_path)
    print_progress(cur_idx, total, f"Computing pair features in {pub_id}...")

    # Load bibliography, reference entries, and ground truth
    bib_entries = load_bib_entries(dir_path)
    ref_entries = load_ref_entries(dir_path)
    ml_data = load_ml_data(dir_path)
    if not bib_entries or not ref_entries or not ml_data or not ml_data.get('groundtruth'):
        return None, None, None, None, None

    ground_truth: dict[str, str] = ml_data.get('groundtruth', {})
    partition: str = ml_data.get('partition', '')

    # Filter out bibliography entries not in ground truth
    filtered_bib_entries = [b for b in bib_entries if b['id'] in ground_truth]
    bib_entries = filtered_bib_entries

    extractor = TextFeatureExtractor()
    bib_entries, ref_entries = extractor.clean_unusable_entries(bib_entries, ref_entries)
    X_bib, X_ref = extractor.fit_transform(bib_entries, ref_entries)

    pair_features: list[np.ndarray] = []
    labels: list[int] = []
    id_pairs: list[tuple[str, str]] = []
    ref_ids = list(ref_entries.keys())
    ref_items = [ref_entries[k] for k in ref_ids]
    for i, b in enumerate(bib_entries):
        for j, rid in enumerate(ref_ids):
            # Compute pair features
            features = extractor.pair_features(
                b, ref_items[j],
                X_bib[i], X_ref[j]
            )
            pair_features.append(features)
            # Label: 1 if match, 0 otherwise
            labels.append(1 if ground_truth.get(b['id']) == rid else 0)
            id_pairs.append((b['id'], rid))

    return pub_id, pair_features, labels, id_pairs, partition


def supervised_bibliography_matching(root_dir='data', max_workers=multiprocessing.cpu_count(), quiet=False, overwrite=False):
    """Supervised bibliography matching with feature extraction."""
    selected_files = glob(os.path.join(root_dir, '*', 'pred.json'))
    pub_ids = [file.split(os.sep)[-2] for file in selected_files]
    if not selected_files:
        logger.warning("No pred.json files found for supervised bibliography matching. "
                       "Please ensure that the hierarchical parsing pipeline has been run "
                       "and that pred.json files are present in the publication directories "
                       "and contain the groundtruth field.")
        return

    # Load and compute features for all bibliography-reference pairs
    dataset = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        total = len(pub_ids)
        futures = [
            executor.submit(compute_pair_features, os.path.join(root_dir, pub), i, total)
            for i, pub in enumerate(pub_ids)
        ]

        n_err = 0
        n_skip = 0
        for i, future in enumerate(futures):
            try:
                res = future.result()
                if all([v is not None for v in res]):
                    pub_id, X, y, id_pairs, partition = res
                    dataset.extend([(pub_id, X[j], y[j], *id_pairs[j], partition) for j in range(len(y))])
                else:
                    n_skip += 1
            except Exception as e:
                if not quiet:
                    logger.error(f"Failed to compute features of {pub_ids[i]}", exc_info=e)
                n_err += 1
        logger.info(f"Succeeded feature computation of {len(pub_ids) - n_err} over {len(pub_ids)} publications.")
        if not quiet:
            logger.info(f"Skipped {n_skip} publications due to missing data")
    if not dataset:
        logger.warning("No data available for supervised matching.")
        return

    dataset_df = pd.DataFrame(dataset, columns=['pub_id', 'features', 'label', 'bib_id', 'ref_id', 'partition'])
    if not quiet:
        logger.info(f"Training set size: {len(dataset_df[dataset_df['partition'] == 'train'])}")
        logger.info(f"Validation set size: {len(dataset_df[dataset_df['partition'] == 'valid'])}")
        logger.info(f"Test set size: {len(dataset_df[dataset_df['partition'] == 'test'])}")

    model = Matcher()

    # Hyperparameter tuning
    if not quiet: logger.info("Tuning hyperparameters...")
    valid_data = dataset_df[dataset_df['partition'] == 'valid']
    X_valid = np.stack(valid_data['features'].to_numpy())
    y_valid = valid_data['label'].to_numpy()
    model.tune_hyperparameters(X_valid, y_valid)

    # Training
    if not quiet: logger.info("Training model...")
    train_data = dataset_df[dataset_df['partition'] == 'train']
    X_train = np.stack(train_data['features'].to_numpy())
    y_train = train_data['label'].to_numpy()
    model.fit(X_train, y_train)

    # Compute probabilities for the entire dataset for evaluation and saving
    if not quiet: logger.info("Computing predictions...")
    X = np.stack(dataset_df['features'].to_numpy())
    probs = model.predict_proba(X)[:, 1]
    dataset_df['prob'] = probs

    # Evaluation on test set
    if not quiet: logger.info("Evaluating on test set...")
    mrr = Matcher.compute_mrr_from_pairs(dataset_df[dataset_df['partition'] == 'test'])
    logger.info(f"Test MRR: {mrr:.4f}")

    # Save predictions back to pred.json files
    if not quiet: logger.info("Saving predictions...")
    candidate_lists = Matcher.convert_to_candidate_lists(dataset_df)
    for pub_id in pub_ids:
        dir_path = os.path.join(root_dir, pub_id, 'pred.json')
        if not os.path.exists(dir_path):
            continue
        data = json.load(open(dir_path))
        gt = data.get('groundtruth', {})
        pred = data.get('prediction', {})
        if not overwrite and pred:
            if not quiet:
                logger.info(f"Skipping saving predictions in {pub_id} (predictions exist)")
            continue
        bib_ids = gt.keys()
        for bib_id in bib_ids:
            if pub_id in candidate_lists and bib_id in candidate_lists[pub_id]:
                pred[bib_id] = candidate_lists[pub_id][bib_id]
            else:
                pred[bib_id] = []
        data['prediction'] = pred
        json.dump(data, open(dir_path, 'w'), indent=2)


def main():
    parser = argparse.ArgumentParser(description="arXiv Paper Scraper and LaTeX Reference Matching Toolkit")
    parser.add_argument("--root_dir", type=str, default="data", help="Root directory of the dataset")
    subparsers = parser.add_subparsers(dest="subcommand", required=True, help="Subcommand to execute")

    # Scrape subcommand
    parser_scrape = subparsers.add_parser("scrape", help="Download arXiv papers, metadata, and references")
    parser_scrape.add_argument("--start-id", type=str, required=True,
                               help="Starting arXiv ID (format: YYMM.NNNNN, e.g., 2501.19065)")
    parser_scrape.add_argument("--end-id", type=str, required=True,
                               help="Ending arXiv ID (format: YYMM.NNNNN, e.g., 2502.04657)")
    parser_scrape.add_argument("--total", type=int, default=5000,
                               help="Total number of papers to process, if range spans two months")

    # Parse subcommand
    parser_parse = subparsers.add_parser("parse", help="Extract hierarchical structures and references from raw LaTeX sources")
    parser_parse.add_argument("--pub_ids", type=str, default=None, help="List of publication IDs (comma-separated) to process")
    parser_parse.add_argument("--pub_id_list_file", type=str, default=None, help="Path to a text file containing publication IDs (one per line)")
    parser_parse.add_argument("--overwrite", action="store_true", help="Overwrite existing files or data generated during previous runs")
    parser_parse.add_argument("--max_workers", type=int, default=multiprocessing.cpu_count(), help="Maximum number of worker processes running concurrently")
    parser_parse.add_argument("--quiet", action="store_true", help="Suppress output messages")

    # Create ML Data Files subcommand
    parser_pred = subparsers.add_parser("create_pred_files", help="Create pred.json files for specified publications")
    parser_pred.add_argument("--pub_ids", type=str, default=None, help="List of publication IDs (comma-separated) to process")
    parser_pred.add_argument("--pub_id_list_file", type=str, default=None, help="Path to a text file containing publication IDs")
    parser_pred.add_argument("--partition", type=str, choices=["train", "valid", "test"], default="train", help="Dataset partition value for pred.json files")
    parser_pred.add_argument("--overwrite", action="store_true", help="Overwrite existing files")

    # Auto label subcommand
    parser_label = subparsers.add_parser("auto_label", help="Automatically label reference entries via heuristic matching")
    parser_label.add_argument("--pub_ids", type=str, default=None, help="List of publication IDs (comma-separated) to process")
    parser_label.add_argument("--pub_id_list_file", type=str, default=None, help="Path to a text file containing publication IDs")
    parser_label.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parser_label.add_argument("--max_workers", type=int, default=multiprocessing.cpu_count(), help="Maximum number of worker processes running concurrently")
    parser_label.add_argument("--quiet", action="store_true", help="Suppress output messages")

    # Supervised match subcommand
    parser_match = subparsers.add_parser("supervised_match", help="Perform reference matching using supervised learning model")
    parser_match.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions")
    parser_match.add_argument("--max_workers", type=int, default=multiprocessing.cpu_count(), help="Maximum number of worker processes running concurrently")
    parser_match.add_argument("--quiet", action="store_true", help="Suppress output messages")

    args = parser.parse_args()

    # Parse pub_ids strings into lists if present
    pub_ids_list = None
    if hasattr(args, "pub_ids") and args.pub_ids:
        pub_ids_list = args.pub_ids.split(",")
    if hasattr(args, "pub_id_list_file") and args.pub_id_list_file:
        with open(args.pub_id_list_file, "r") as f:
            pub_ids_list = [line.strip() for line in f if line.strip()]

    if args.subcommand == "scrape":
        scrape_papers(start_id=args.start_id, end_id=args.end_id, total=args.total, root_dir=args.root_dir)
    elif args.subcommand == "parse":
        hierarchical_parsing_pipeline(args.root_dir, pub_ids_list, args.max_workers, args.quiet, args.overwrite)
    elif args.subcommand == "create_pred_files":
        if not pub_ids_list:
            logger.error("error: --pub_ids or --pub_id_list_file must be provided for 'create_pred_files' task.")
            exit(1)
        create_ml_data_files(args.root_dir, pub_ids_list, args.partition, args.overwrite)
    elif args.subcommand == "auto_label":
        automatic_labeling(args.root_dir, pub_ids_list, args.max_workers, args.quiet, args.overwrite)
    elif args.subcommand == "supervised_match":
        supervised_bibliography_matching(args.root_dir, args.max_workers, args.quiet, args.overwrite)


if __name__ == "__main__":
    main()
