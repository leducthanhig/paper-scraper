import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import spmatrix


class TextFeatureExtractor:
    """Extract text-based features using TF-IDF vectorization and compute pairwise features."""

    def __init__(self, analyzer="char", ngram_range=(3, 5), max_features: int | None = None):
        """Initialize the TextFeatureExtractor with a TF-IDF vectorizer.
        Args:
            analyzer (str): Type of analyzer to use ('word' or 'char').
            ngram_range (tuple[int, int]): The lower and upper boundary of the range of n-values for different n-grams to be extracted.
            max_features (int | None): Maximum number of features for the TF-IDF vectorizer.
        """
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            max_features=max_features,
        )


    def clean_unusable_entries(self,
                              bib_entries: list[dict[str, str | dict]],
                              ref_entries: dict[str, dict[str, str | list[str]]]
                              ) -> tuple[list[dict[str, str | dict]], dict[str, dict[str, str | list[str]]]]:
        """Filter out unusable bibliography and reference entries.
        Args:
            bib_entries (list[dict]): List of bibliography entries.
            ref_entries (dict[str, dict]): Dictionary of reference entries keyed by reference ID.
        Returns:
            tuple: (filtered_bib_entries, filtered_ref_entries)
        """
        filtered_bib = [b for b in bib_entries
                        if TextFeatureExtractor._is_usable_bib(b.get("details", {}))]
        filtered_ref = {rid: r for rid, r in ref_entries.items()
                        if TextFeatureExtractor._is_usable_ref(r)}
        return filtered_bib, filtered_ref



    def fit_transform(self,
                      bib_entries: list[dict[str, str | dict]],
                      ref_entries: dict[str, dict[str, str | list[str]]]) -> tuple[spmatrix, spmatrix]:
        """Fit the TF-IDF vectorizer on the combined titles from bib_entries and ref_entries,
        and transform them into TF-IDF features.
        Args:
            bib_entries (list[dict]): List of bibliography entries.
            ref_entries (dict[str, dict]): Dictionary of reference entries keyed by reference ID.
        Returns:
            tuple: (X_bib, X_ref) TF-IDF feature matrices for bib_entries and ref_entries.
        """
        bib_titles = [TextFeatureExtractor.normalize_title(b["details"].get("title", ""))
                      for b in bib_entries]
        ref_titles = [TextFeatureExtractor.normalize_title(r.get("paper_title") or "")
                      for r in ref_entries.values()]

        X = self.vectorizer.fit_transform(bib_titles + ref_titles)
        return X[:len(bib_titles)], X[len(bib_titles):]


    def pair_features(self,
                      bib_entry: dict[str, str | dict[str, str]],
                      ref_entry: dict[str, str | list[str]],
                      bib_title_vec: spmatrix,
                      ref_title_vec: spmatrix):
        """Compute feature vector for (bib_entry, ref_entry) pair.
        Args:
            bib_entry (dict): Bibliography entry.
            ref_entry (dict): Reference entry.
            bib_title_vec (spmatrix): TF-IDF vector for the bib_entry title.
            ref_title_vec (spmatrix): TF-IDF vector for the ref_entry title.
        Returns:
            np.ndarray: Feature vector [title_sim, fam_jaccard, fi_jaccard, year_score].
        """
        # Title similarity
        title_sim = float(cosine_similarity(bib_title_vec, ref_title_vec)[0, 0])

        # Author Jaccard similarities
        bib_auth = bib_entry["details"].get("author", "")
        ref_auths = ref_entry.get("authors", [])
        bib_fam, bib_fi = TextFeatureExtractor._authors_to_signature_sets_from_bib(bib_auth)
        ref_fam, ref_fi = TextFeatureExtractor._authors_to_signature_sets_from_ref(ref_auths)
        fam_jaccard = TextFeatureExtractor._jaccard(bib_fam, ref_fam)
        fi_jaccard = TextFeatureExtractor._jaccard(bib_fi, ref_fi)

        # Year score
        by = TextFeatureExtractor._bib_year(bib_entry["details"])
        ry = TextFeatureExtractor._ref_year(ref_entry)
        year_score = TextFeatureExtractor._compute_year_score(by, ry)

        return np.array([title_sim, fam_jaccard, fi_jaccard, year_score], dtype=float)


    @staticmethod
    def _is_usable_ref(ref_item: dict[str, str | list[str]]):
        """Check if a reference item is usable based on the presence of a title."""
        # require at least title to compute a meaningful similarity
        t = (ref_item.get("paper_title") or "").strip()
        return bool(t)


    @staticmethod
    def _is_usable_bib(bib_details: dict[str, str]):
        """Check if a bibliography entry is usable based on the presence of a title."""
        # require at least title (author/year can be missing)
        t = (bib_details.get("title") or "").strip()
        return bool(t)


    @staticmethod
    def remove_latex(s: str):
        """Remove LaTeX commands and math from a string."""
        # remove inline math
        s = re.sub(r'\$.*?\$', ' ', s)
        # remove LaTeX escaped special characters
        s = re.sub(r'\\[\^`\'\"]', '', s)
        return s


    @staticmethod
    def strip_diacritics(s: str):
        """Strip diacritics from a string."""
        nk = unicodedata.normalize('NFKD', s)
        return ''.join(c for c in nk if not unicodedata.combining(c))


    @staticmethod
    def normalize_title(title: str):
        """Normalize a title string by removing LaTeX, diacritics, and punctuation, and lowercasing."""
        title = TextFeatureExtractor.remove_latex(title)
        title = TextFeatureExtractor.strip_diacritics(title)
        # Replace unicode characters (e.g., double/single quotes, dashes) with spaces
        title = re.sub(r'[“”‘’–—]', ' ', title)
        # Replace punctuation with spaces
        title = re.sub(r'[-:;,.\/\\()\[\]{}\'"?!]', ' ', title)
        # Normalize whitespace
        title = re.sub(r'\s+', ' ', title).strip()
        return title.lower()


    @staticmethod
    def split_bib_authors(author_field: str):
        """Split a BibTeX author field into individual author names.
        Args:
            author_field (str): The author field from a BibTeX entry.
        Returns:
            list: List of individual author names.
        """
        s = author_field or ""
        s = re.sub(r'(,?\s+et\s+al\.?)', '', s, flags=re.IGNORECASE).strip()
        if not s:
            return []

        # 1) BibTeX standard: 'Smith, John and Doe, Jane and ...' -> split on ' and '
        if re.search(r'\s+and\s+', s, flags=re.IGNORECASE):
            parts = [p.strip() for p in re.split(r'\s+and\s+', s, flags=re.IGNORECASE) if p.strip()]

            # Heuristic: detect 'A, B, C, and D' pattern
            if len(parts) == 2:
                left, right = parts
                if ',' in left and ',' not in right:
                    # Likely 'J. Smith, J. Doe, and A. Brown' pattern
                    # Re-split left on commas
                    left_authors = [p.strip() for p in left.split(',') if p.strip()]
                    return left_authors + [right]
                elif re.search(r'\.,', left):
                    # Likely 'Smith, J., Doe, J., and Brown, A.' pattern
                    # Remove 'and' and leave it re-split on commas at case 3
                    s = re.sub(r'\s+and\s+', ' ', s, flags=re.IGNORECASE)
                else:
                    return parts
            else:
                return parts

        # 2) Semicolon-separated: 'Smith, J.; Doe, J.'
        if ';' in s:
            return [p.strip() for p in s.split(';') if p.strip()]

        # 3) Comma-separated non-BibTeX lists: 'Smith, J., Doe, J., Brown, A.'
        # Comma-pair heuristic: 'Last, First, Last, First' pairing
        chunks = [c.strip() for c in s.split(',') if c.strip()]
        if len(chunks) >= 2 and len(chunks) % 2 == 0:
            # Pair up: (0,1), (2,3), ...
            paired = [f"{chunks[i]}, {chunks[i+1]}" for i in range(0, len(chunks), 2)]
            return paired

        # Fallback: treat whole thing as one token
        return [s]


    @staticmethod
    def normalize_person_name(name: str):
        """Normalize a person's name to (family, initial).
        Args:
            name (str): The full name of the person.
        Returns:
            tuple: (family, initial) in lowercase.

        Works for:
        - "Smith, J." / "Smith, John"
        - "Wei-Bin Kou"
        - "B. Kantarci"
        - "H.-G. Jin"
        """
        s = TextFeatureExtractor.remove_latex(name or "")
        s = TextFeatureExtractor.strip_diacritics(s)
        s = re.sub(r'\s+', ' ', s).strip()
        if not s:
            return ("", "")

        if ',' in s:
            family, given = [x.strip() for x in s.split(',', 1)]
        else:
            toks = s.split()
            family = toks[-1] if toks else ""
            given = " ".join(toks[:-1]) if len(toks) > 1 else ""

        # keep letters, hyphen, apostrophe in family; drop other punctuation
        family = re.sub(r"[^A-Za-z\-']", "", family).lower()
        m = re.search(r"[A-Za-z]", given)
        initial = m.group(0).lower() if m else ""
        return (family, initial)


    @staticmethod
    def _authors_to_signature_sets_from_bib(author_field: str):
        """Convert a BibTeX author field into sets of family names and family+initial signatures.
        Args:
            author_field (str): The author field from a BibTeX entry.
        Returns:
            tuple: (set of family names, set of family+initial signatures)
        """
        fam, fi = set(), set()
        for a in TextFeatureExtractor.split_bib_authors(author_field):
            f, i = TextFeatureExtractor.normalize_person_name(a)
            if f:
                fam.add(f)
                if i:
                    fi.add(f"{f}_{i}")
        return fam, fi


    @staticmethod
    def _authors_to_signature_sets_from_ref(authors_list: list[str]):
        """Convert a list of author names from a reference into sets of family names and family+initial signatures.
        Args:
            authors_list (list): List of author names from a reference.
        Returns:
            tuple: (set of family names, set of family+initial signatures)
        """
        fam, fi = set(), set()
        for a in (authors_list or []):
            f, i = TextFeatureExtractor.normalize_person_name(a)
            if f:
                fam.add(f)
                if i:
                    fi.add(f"{f}_{i}")
        return fam, fi


    @staticmethod
    def _jaccard(a: set, b: set):
        """Compute the Jaccard similarity between two sets.
        Args:
            a (set): First set.
            b (set): Second set.
        Returns:
            float: Jaccard similarity.
        """
        if not a and not b:
            return 0.0
        u = a | b
        return (len(a & b) / len(u)) if u else 0.0


    @staticmethod
    def _ref_year(ref_item: dict[str, str | list[str]]):
        """Extract the year from a reference item.
        Args:
            ref_item (dict): Reference item containing submission_date.
        Returns:
            int or None: Year if available, else None.
        """
        # references.json has submission_date: "YYYY-MM-DD"
        d = (ref_item.get("submission_date") or "").strip()
        m = re.match(r"^(\d{4})-\d{2}-\d{2}$", d)
        return int(m.group(1)) if m else None


    @staticmethod
    def _bib_year(bib_details: dict[str, str]):
        """Extract the year from a BibTeX details dictionary.
        Args:
            bib_details (dict): BibTeX details dictionary.
        Returns:
            int or None: Year if available, else None.
        """
        y = (bib_details.get("year") or "").strip()
        return int(y) if y.isdigit() else None


    @staticmethod
    def _compute_year_score(y_bib: int | None, y_ref: int | None):
        """Compute a soft year score between two years.
        Args:
            y_bib (int | None): Year from the BibTeX entry.
            y_ref (int | None): Year from the reference entry.
        Returns:
            float: Year similarity score.
        """
        if y_bib is None or y_ref is None:
            return 0.0
        d = abs(y_bib - y_ref)
        if d == 0:
            return 1.0
        if d == 1:
            return 0.5
        return 0.0
