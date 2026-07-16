import sys
import time
import logging
import os
import re
import json
import hashlib
from glob import glob
from collections import defaultdict
from typing import Literal

from .parser import HierarchicalParser
from .feature_extractor import TextFeatureExtractor


logger = logging.getLogger(__name__)


class Node:
    LEAF_NODE_TYPES = HierarchicalParser.NON_NESTING_ENVIRONMENTS \
                    + ['sentence', 'title', 'displaymath']


    def __init__(self,
                 node_name: str,
                 node_type: str,
                 content: str = '',
                 children: list['Node'] = None,
                 parent: 'Node' = None):
        """A node in the hierarchical tree.
        Args:
            node_name (str): The unique name of the node.
            node_type (str): The type of the node (environment/command).
            content (str, optional): The content of the node. Defaults to ''.
            children (list[Node], optional): The child nodes. Defaults to None.
            parent (Node, optional): The parent node. Defaults to None.
        """
        self.name = node_name
        self.content = content
        self.children = children if children is not None else []
        self.parent = parent
        self.is_leaf = node_type in Node.LEAF_NODE_TYPES


    def add_child(self, child: 'Node'):
        """Add a child node to this node.
        Args:
            child (Node): The child node to add.
        """
        child.parent = self
        self.children.append(child)


def setup_logging(log_dir: str = 'logs'):
    """Setup logging to file and console.
    Returns:
        logging.Logger: Configured logger instance.
    """
    # Clear any existing handlers to avoid duplicate log messages
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # Create file handler
    file_name = time.strftime('%Y%m%d_%H%M%S') + '.log'
    file_handler = logging.FileHandler(os.path.join(log_dir, file_name), mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    # Create console handler with explicit stdout
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    # Configure root logger
    logging.root.setLevel(logging.INFO)
    logging.root.addHandler(file_handler)
    logging.root.addHandler(console_handler)

    logger = logging.getLogger(__name__)
    logger.info("Logging system initialized")
    return logger


def find_main_file(root_dir: str, quiet=False):
    """Find the main LaTeX file in the given root directory.
    Args:
        root_dir (str): The root directory to search for the main LaTeX file.
        quiet (bool): If True, suppresses output.
    Returns:
        (str or None): The path to the main LaTeX file, or None if not found.
    """
    TITLE_PATTERN = re.compile(r'\\[a-z]*title(?:\[[^\]]*\])?\{(.+?)\}')
    ABSTRACT_PATTERN = re.compile(r'\\begin\{abstract\}')
    MAKETITLE_PATTERN = re.compile(r'\\maketitle')
    INPUT_PATTERN = re.compile(r'\\input\{(.+?)\}')

    candidates: list[str] = []
    target_str = r'\documentclass'
    files_at_root = sorted(glob(os.path.join(root_dir, '*.tex')))

    # First pass: look for \documentclass
    for file in files_at_root:
        try:
            with open(file, 'r', encoding='utf-8', errors='ignore') as f:
                for raw in f:
                    line = raw.split('%', 1)[0].strip().lower()
                    if not line:
                        continue
                    if line.startswith(target_str):
                        candidates.append(file)
                        break
        except Exception as e:
            logger.error(f'Could not read file {file}', exc_info=e)
            continue

    # Second pass: if multiple candidates found, score them
    if len(candidates) == 0:
        if not quiet:
            logger.warning(f'No main file found for {root_dir}')
        return None

    elif len(candidates) == 1:
        return candidates[0]

    elif len(candidates) > 1:
        best_match: str | None = None
        best_score = -1
        title = json.load(open(os.path.join(root_dir, '..', '..', 'metadata.json'))).get('paper_title', '').strip().lower()
        for file in candidates:
            score = 0
            found = {
                'title': False,
                'abstract': False,
                'maketitle': False,
                'input': False
            }
            try:
                with open(file, 'r', encoding='utf-8', errors='ignore') as f:
                    for raw in f:
                        line = raw.split('%', 1)[0].strip().lower()
                        if not line:
                            continue

                        if not found['title']:
                            match_title = TITLE_PATTERN.search(line)
                            if match_title:
                                extracted_title = match_title.group(1).strip()
                                if extracted_title == title:
                                    score += 2

                        if not found['abstract']:
                            if ABSTRACT_PATTERN.search(line):
                                found['abstract'] = True
                                score += 1

                        if not found['maketitle']:
                            if MAKETITLE_PATTERN.search(line):
                                found['maketitle'] = True
                                score += 1

                        if not found['input']:
                            if INPUT_PATTERN.search(line):
                                found['input'] = True
                                score += 1

                        if all(found.values()):
                            break

                if score > best_score:
                    best_score = score
                    best_match = file

            except Exception as e:
                logger.error(f'Could not process file {file} for scoring', exc_info=e)
                continue

        if best_match:
            return best_match

    if not quiet:
        logger.warning(f'Could not determine a single main file for {root_dir}')
    return None


def print_progress(cur_idx: int, total: int, message: str):
    """Prints progress information to the console.
    Args:
        cur_idx (int): The current index of the task.
        total (int): The total number of tasks.
        message (str): The message to display.
    """
    width = len(str(total))
    print(f"\r[{cur_idx + 1:{width}}/{total}] {message}", end='')


def compute_node_hash(node: Node):
    """Hash leaf or inner node based on content
    Args:
        node (Node): The node to compute the hash for.
    Returns:
        str: The SHA-256 hash of the node's content.
    """
    if node.is_leaf:
        content = node.content.encode('utf-8')
    else:
        # Sort child hashes for deterministic ordering
        child_hashes = sorted([compute_node_hash(child) for child in node.children])
        content = '|'.join(child_hashes).encode('utf-8')
    return hashlib.sha256(content).hexdigest()


def deduplicate_trees(version_trees: list[Node]):
    """Deduplicate across multiple version trees
    Args:
        version_trees (list[Node]): List of root nodes of version trees.
    Returns:
        Node: The root node of the deduplicated tree.
    """
    hash_index: defaultdict[str, list[Node]] = defaultdict(list)

    # Build hash index (bottom-up)
    def index_tree(node):
        node_hash = compute_node_hash(node)
        hash_index[node_hash].append(node)
        for child in node.children:
            index_tree(child)

    for tree in version_trees:
        index_tree(tree)

    # Merge duplicates
    canonical_nodes: dict[str, Node] = {}
    for content_hash, duplicate_nodes in hash_index.items():
        canonical = duplicate_nodes[0]
        canonical_nodes[content_hash] = canonical

        for duplicate in duplicate_nodes[1:]:
            redirect_references(duplicate, canonical)


def redirect_references(old_node: Node, new_node: Node):
    """Update parent references to point to canonical node
    Args:
        old_node (Node): The duplicate node to be replaced.
        new_node (Node): The canonical node to replace with.
    """
    if old_node.parent:
        old_node.parent.children = [
            new_node if child is old_node else child
            for child in old_node.parent.children
        ]


def load_tree(file_path: str):
    """Loads a hierarchical tree from a JSON file.
    Args:
        file_path (str): The path to the JSON file.
    Returns:
        Node: The root node of the hierarchical tree.
    """
    hierarchy_data = json.load(open(file_path))
    if not hierarchy_data:
        return None
    hierarchy = hierarchy_data['hierarchy']
    elements = hierarchy_data['elements']

    node_dict: dict[str, Node] = {}
    for node_name, node_content in elements.items():
        node_dict[node_name] = Node(
            node_name=node_name,
            node_type=node_name.split('_')[1],
            content=node_content
        )

    root: Node | None = None
    for node_name, parent_name in hierarchy.items():
        if parent_name and parent_name in node_dict:
            node_dict[parent_name].add_child(node_dict[node_name])
        elif not parent_name:
            root = node_dict[node_name]

    return root


def save_merged_trees(roots: list[Node], output_file: str):
    """Saves the hierarchical tree to a JSON file.
    Args:
        roots (list[Node]): The root nodes of the hierarchical trees.
        output_file (str): The path to the output JSON file.
    """
    elements: dict[str, str] = {}
    hierarchy: list[dict[str, str]] = [{} for _ in range(len(roots))]
    def serialize_node(node: Node, hierarchy: dict[str, str], elements: dict[str, str]):
        hierarchy[node.name] = node.parent.name if node.parent else None
        elements[node.name] = node.content
        for child in node.children:
            serialize_node(child, hierarchy, elements)

    for i in range(len(roots)):
        serialize_node(roots[i], hierarchy[i], elements)

    out_dict = {
        'elements': elements,
        'hierarchy': {f"v{i + 1}": hierarchy[i] for i in range(len(roots))}
    }
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(out_dict, f, indent=2, ensure_ascii=False)


def remove_duplicate_matches(matches: dict[str, tuple[str, float]]) -> dict[str, str]:
    """Remove duplicate matches from bibliography matching results.
    Args:
        matches (dict): Mapping from bibliography entry keys to matched reference IDs and scores.
    Returns:
        dict: Deduplicated mapping from bibliography entry keys to matched reference IDs.
    """
    used_ref_ids = set()
    deduped_matches = {}

    # Sort by score descending
    sorted_matches = sorted(matches.items(), key=lambda x: x[1][1], reverse=True)

    for bib_id, (ref_id, _) in sorted_matches:
        if ref_id not in used_ref_ids:
            deduped_matches[bib_id] = ref_id
            used_ref_ids.add(ref_id)

    return deduped_matches


def load_bib_entries(dir_path: str):
    """Load bibliography entries from a .bib file.
    Args:
        dir_path (str): The root directory of the publication.
    Returns:
        list[dict]: List of bibliography entries.
    """
    bib_file = os.path.join(dir_path, 'refs.bib')
    if not os.path.exists(bib_file):
        return None

    # Load bibliography entries
    bib_entries = HierarchicalParser.parse_bib_file(bib_file)
    return bib_entries


def load_ref_entries(dir_path: str) -> dict[str, dict] | None:
    """Load reference entries from a JSON file.
    Args:
        dir_path (str): The root directory of the publication.
    Returns:
        dict[str, dict]: Dictionary of reference entries keyed by reference ID.
    """
    ref_file = os.path.join(dir_path, 'references.json')
    if not os.path.exists(ref_file):
        return None

    # Load reference entries
    ref_entries = json.load(open(ref_file))
    return ref_entries


def create_ml_data_files(root_dir: str,
                         pub_ids: list[str],
                         partition: Literal['train', 'valid', 'test'] = 'train',
                         overwrite: bool = False):
    """Create machine learning data files for bibliography matching.
    Args:
        root_dir (str): The root directory of the dataset.
        pub_ids (list[str]): List of publication IDs to process.
        partition (Literal['train', 'valid', 'test']): The dataset partition.
    """
    for pub_id in pub_ids:
        file_path = os.path.join(root_dir, pub_id, 'pred.json')
        if os.path.exists(file_path) and not overwrite:
            logger.info(f"File {file_path} already exists. Skipping...")
            continue
        content = {
            'partition': partition,
            'groundtruth': {},
            'prediction': {}
        }
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(content, f, indent=2)
    logger.info(f"Succeeded in creating ML data files for {len(pub_ids)} publications.")


def automatic_bib_matching(bib_entries: list[dict[str, str | dict[str, str]]],
                              ref_entries: dict[str, dict[str, str | list[str]]]):
    """Automatically match bibliography entries to reference entries.
    Args:
        bib_entries (list[dict]): List of bibliography entries.
        ref_entries (dict[str, dict]): Dictionary of reference entries keyed by reference ID.
    Returns:
        dict: Mapping from bibliography entry keys to matched reference IDs.
    """
    extractor = TextFeatureExtractor()
    bib_entries, ref_entries = extractor.clean_unusable_entries(bib_entries, ref_entries)
    X_bib, X_ref = extractor.fit_transform(bib_entries, ref_entries)

    top1 = {}
    ref_ids = list(ref_entries.keys())
    ref_items = [ref_entries[k] for k in ref_ids]
    for i, b in enumerate(bib_entries):
        scores = []
        for j, rid in enumerate(ref_ids):
            # Compute pair features
            title_sim, fam_sim, fi_sim, y_sim = extractor.pair_features(
                b, ref_items[j],
                X_bib[i], X_ref[j]
            )
            # Combine scores
            # weights: title strongest, author next, year weakest (because bib year can be wrong)
            s = (0.5 * title_sim +
                 0.2 * fam_sim +
                 0.2 * fi_sim +
                 0.1 * y_sim)

            scores.append((rid, s))

        scores.sort(key=lambda x: x[1], reverse=True)
        if scores[0][1] < 0.6:
            continue  # No good match found
        # Take top match
        top1[b['id']] = scores[0]

    return remove_duplicate_matches(top1)


def load_ml_data(dir_path: str) -> dict[str, str | dict] | None:
    """Load machine learning metadata from JSON file.
    Args:
        dir_path (str): The root directory of the publication.
    Returns:
        dict: Dictionary containing metadata for ML pipeline.
    """
    file_path = os.path.join(dir_path, 'pred.json')
    if not os.path.exists(file_path):
        return None
    return json.load(open(file_path))
