import logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


logger = logging.getLogger(__name__)


class Matcher:
    """A class for matching items using logistic regression."""

    DEFAULT_PARAM_GRID = {
        'C': [0.01, 0.1, 1.0, 10.0, 100.0],
        'class_weight': [None, 'balanced']
    }

    def __init__(self):
        """Initialize the Matcher with a logistic regression model."""
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, solver='lbfgs', random_state=2026)
        )
        self.is_fitted = False


    def tune_hyperparameters(self, X: np.ndarray, y: np.ndarray, param_grid: dict | None = None, cv: int = 3):
        """Tune hyperparameters using RandomizedSearchCV.
        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target vector.
            param_grid (dict): Dictionary with parameters names as keys and lists of parameter settings to try as values.
            cv (int): Number of cross-validation folds.
        """
        if param_grid is None:
            param_grid = self.DEFAULT_PARAM_GRID

        # adapt grid keys for pipeline ('logisticregression' step name may vary) -> use step name 'logisticregression'
        pg = {f"logisticregression__{k}": v for k, v in param_grid.items()}
        search = RandomizedSearchCV(self.model, pg, cv=cv, scoring='accuracy', n_jobs=-1, random_state=2026)
        search.fit(X, y)

        self.model = search.best_estimator_
        self.is_fitted = True


    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit the logistic regression model.
        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target vector.
        """
        self.model.fit(X, y)
        self.is_fitted = True


    def predict(self, X: np.ndarray):
        """Predict class labels for samples in X.
        Args:
            X (np.ndarray): Feature matrix.
        Returns:
            np.ndarray: Predicted class labels.
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")
        return self.model.predict(X)


    def predict_proba(self, X: np.ndarray):
        """Predict class probabilities for samples in X.
        Args:
            X (np.ndarray): Feature matrix.
        Returns:
            np.ndarray: Predicted class probabilities.
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")
        return self.model.predict_proba(X)


    def rank(self, X: np.ndarray, k: int = 5):
        """Return top k predicted class indices for each sample in X.
        Args:
            X (np.ndarray): Feature matrix.
        Returns:
            np.ndarray: Indices of top k predicted classes for each sample.
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")
        probs = self.model.predict_proba(X)
        topk_indices = np.argsort(probs, axis=1)[:, -k:][:, ::-1]
        return topk_indices


    @staticmethod
    def compute_mrr_from_pairs(pairs: pd.DataFrame, k=5) -> float:
        """Compute Mean Reciprocal Rank (MRR) from given pairs DataFrame on top k predictions.
        Args:
            pairs (pd.DataFrame): DataFrame with columns 'pub_id', 'bib_id', 'ref_id', 'label', and 'prob'.
        Returns:
            float: The Mean Reciprocal Rank (MRR) score.
        """
        mrr_total = 0.0
        grouped = pairs.groupby(['pub_id', 'bib_id'])
        for _, group in grouped:
            group_sorted = group.sort_values(by='prob', ascending=False)
            ranks = group_sorted.reset_index().index + 1
            ranks = ranks[ranks <= k]
            gt_ranks = ranks[group_sorted['label'].values[:k] == 1]
            if not gt_ranks.empty:
                mrr_total += 1.0 / gt_ranks[0]
        mrr = mrr_total / len(grouped)
        return mrr


    @staticmethod
    def convert_to_candidate_lists(pairs: pd.DataFrame, k: int = 5):
        """Convert pairs DataFrame to candidate lists for each bib_id.
        Args:
            pairs (pd.DataFrame): DataFrame with columns 'pub_id', 'bib_id', 'ref_id', and 'prob'.
            k (int): Number of top candidates to return.
        Returns:
            dict: A dictionary mapping pub_id to another dictionary mapping bib_id to a list of top k ref_ids.
        """
        candidate_lists: dict[str, dict] = {}
        grouped = pairs.groupby(['pub_id', 'bib_id'])
        for (pub_id, bib_id), group in grouped:
            top_candidates = group.sort_values(by='prob', ascending=False).head(k)
            candidate_lists.setdefault(pub_id, {})[bib_id] = top_candidates['ref_id'].tolist()
        return candidate_lists
