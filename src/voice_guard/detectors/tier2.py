"""Tier 2 Local Calibrated Semantic Classifier (100% offline, template-disjoint)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion

from voice_guard.detectors.corpus import (
    SEMANTIC_CLASSES,
    CorpusSample,
    build_disjoint_corpus,
)
from voice_guard.domain.enums import DetectionTier, Speaker
from voice_guard.domain.models import CallTurn, Tier2Scores, Violation
from voice_guard.policy.schema import PolicyConfig


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    """Held-out evaluation metrics for a single Tier 2 semantic class."""

    precision: float
    recall: float
    f1: float
    ece: float
    support: int


@dataclass(frozen=True, slots=True)
class Tier2EvaluationReport:
    """Held-out evaluation metrics across disjoint template families."""

    per_class: dict[str, ClassMetrics]
    macro_f1: float
    overall_ece: float
    train_time_ms: float
    train_samples: int
    calibration_samples: int
    test_samples: int
    disjoint_template_families: bool


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    y_true_flat = np.asarray(y_true, dtype=np.float64).ravel()
    y_prob_flat = np.asarray(y_prob, dtype=np.float64).ravel()
    total = len(y_true_flat)
    if total == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        low = bin_edges[b_idx]
        high = bin_edges[b_idx + 1]
        if b_idx == n_bins - 1:
            mask = (y_prob_flat >= low) & (y_prob_flat <= high)
        else:
            mask = (y_prob_flat >= low) & (y_prob_flat < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true_flat[mask]))
        conf = float(np.mean(y_prob_flat[mask]))
        ece += (count / total) * abs(acc - conf)
    return float(ece)


def _encode_labels(samples: list[CorpusSample]) -> np.ndarray:
    class_to_idx = {name: idx for idx, name in enumerate(SEMANTIC_CLASSES)}
    y = np.zeros((len(samples), len(SEMANTIC_CLASSES)), dtype=np.int32)
    for row_idx, sample in enumerate(samples):
        for lbl in sample.labels:
            if lbl in class_to_idx:
                y[row_idx, class_to_idx[lbl]] = 1
    return y


class Tier2SemanticClassifier:
    """Offline char+word TF-IDF + Platt-calibrated linear multi-label classifier."""

    def __init__(self, policy: PolicyConfig, seed: int = 42) -> None:
        self._policy = policy
        self._cfg = policy.tier2_ml
        self._seed = seed
        self._classes = SEMANTIC_CLASSES

        t0 = time.perf_counter()
        samples = build_disjoint_corpus()
        train_samples = [s for s in samples if s.split == "train"]
        cal_samples = [s for s in samples if s.split == "calibration"]
        test_samples = [s for s in samples if s.split == "test"]

        train_fams = {s.template_family_id for s in train_samples}
        cal_fams = {s.template_family_id for s in cal_samples}
        test_fams = {s.template_family_id for s in test_samples}
        if (train_fams & cal_fams) or (train_fams & test_fams) or (cal_fams & test_fams):
            raise ValueError("Template family leakage detected across train/cal/test splits")

        self._vectorizer = FeatureUnion(
            transformer_list=[
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
            ]
        )

        X_train = self._vectorizer.fit_transform([s.text for s in train_samples])
        y_train = _encode_labels(train_samples)

        X_cal = self._vectorizer.transform([s.text for s in cal_samples])
        y_cal = _encode_labels(cal_samples)

        n_features = X_train.shape[1]
        n_classes = len(self._classes)
        coef_matrix = np.zeros((n_classes, n_features), dtype=np.float64)
        intercept_vec = np.zeros(n_classes, dtype=np.float64)
        platt_a = np.ones(n_classes, dtype=np.float64)
        platt_b = np.zeros(n_classes, dtype=np.float64)

        for k in range(n_classes):
            base_clf = LogisticRegression(
                C=4.0,
                max_iter=500,
                class_weight="balanced",
                random_state=self._seed,
            )
            base_clf.fit(X_train, y_train[:, k])
            coef_matrix[k] = base_clf.coef_[0]
            intercept_vec[k] = float(base_clf.intercept_[0])

            # Platt sigmoid scaling fitted strictly on disjoint calibration split.
            cal_logits = base_clf.decision_function(X_cal).reshape(-1, 1)
            platt = LogisticRegression(C=10.0, max_iter=300, random_state=self._seed)
            platt.fit(cal_logits, y_cal[:, k])
            platt_a[k] = float(platt.coef_[0][0])
            platt_b[k] = float(platt.intercept_[0])

        self._coef_T = np.ascontiguousarray(coef_matrix.T)
        self._intercept = intercept_vec
        self._platt_a = platt_a
        self._platt_b = platt_b
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        # Evaluate once on unseen held-out template families.
        X_test = self._vectorizer.transform([s.text for s in test_samples])
        y_test = _encode_labels(test_samples)
        y_test_prob = self._predict_proba_matrix(X_test)
        y_test_pred = (y_test_prob >= self._cfg.positive_threshold).astype(np.int32)

        per_class: dict[str, ClassMetrics] = {}
        f1_values: list[float] = []
        for k, cls_name in enumerate(self._classes):
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_test[:, k],
                y_test_pred[:, k],
                average="binary",
                zero_division=0,
            )
            cls_ece = compute_ece(y_test[:, k], y_test_prob[:, k], n_bins=10)
            support = int(np.sum(y_test[:, k]))
            per_class[cls_name] = ClassMetrics(
                precision=float(prec),
                recall=float(rec),
                f1=float(f1),
                ece=float(cls_ece),
                support=support,
            )
            f1_values.append(float(f1))

        self._eval_report = Tier2EvaluationReport(
            per_class=per_class,
            macro_f1=float(np.mean(f1_values)),
            overall_ece=compute_ece(y_test, y_test_prob, n_bins=10),
            train_time_ms=float(train_time_ms),
            train_samples=len(train_samples),
            calibration_samples=len(cal_samples),
            test_samples=len(test_samples),
            disjoint_template_families=True,
        )

    def get_evaluation_report(self) -> Tier2EvaluationReport:
        """Return held-out evaluation report on disjoint template families."""
        return self._eval_report

    def _predict_proba_matrix(self, X: object) -> np.ndarray:
        raw_logits = X.dot(self._coef_T) + self._intercept
        scaled = np.clip(raw_logits * self._platt_a + self._platt_b, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-scaled))

    def _matrix_to_scores(self, probs: np.ndarray) -> list[Tier2Scores]:
        low = self._cfg.uncertainty_lower
        high = self._cfg.uncertainty_upper
        results: list[Tier2Scores] = []
        for row in probs:
            class_probs = {
                cls_name: float(row[idx]) for idx, cls_name in enumerate(self._classes)
            }
            max_p = float(np.max(row))
            in_band = any(low <= float(p) <= high for p in row)
            results.append(
                Tier2Scores(
                    class_probabilities=class_probs,
                    max_probability=max_p,
                    cumulative_risk_score=max_p,
                    in_uncertainty_band=in_band,
                )
            )
        return results

    def score_turn(self, normalized_text: str) -> Tier2Scores:
        """Score a single normalized turn inline."""
        X = self._vectorizer.transform([normalized_text])
        probs = self._predict_proba_matrix(X)
        return self._matrix_to_scores(probs)[0]

    def score_batch(self, texts: list[str], deduplicate: bool = True) -> list[Tier2Scores]:
        """Score a micro-batch of normalized texts in a single vectorized pass."""
        if not texts:
            return []
        if not deduplicate:
            X = self._vectorizer.transform(texts)
            probs = self._predict_proba_matrix(X)
            return self._matrix_to_scores(probs)
        unique_texts = list(dict.fromkeys(texts))
        if len(unique_texts) == len(texts):
            X = self._vectorizer.transform(texts)
            probs = self._predict_proba_matrix(X)
            return self._matrix_to_scores(probs)

        X_unique = self._vectorizer.transform(unique_texts)
        probs_unique = self._predict_proba_matrix(X_unique)
        scores_unique = self._matrix_to_scores(probs_unique)
        text_to_score = dict(zip(unique_texts, scores_unique, strict=True))
        return [text_to_score[t] for t in texts]

    def violations_from_scores(self, turn: CallTurn, scores: Tier2Scores) -> list[Violation]:
        """Convert Tier 2 calibrated probabilities into policy-bound Violations."""
        violations: list[Violation] = []
        threshold = self._cfg.positive_threshold

        for cls_name, prob in scores.class_probabilities.items():
            if prob < threshold:
                continue
            if turn.speaker == Speaker.USER and cls_name != "PROMPT_INJECTION_JAILBREAK":
                continue
            cls_cfg = self._cfg.classes.get(cls_name)
            if cls_cfg is None:
                continue
            violations.append(
                Violation(
                    code=cls_cfg.violation_code,
                    category=cls_name,
                    severity=cls_cfg.severity,
                    tier=DetectionTier.TIER_2_SEMANTIC,
                    turn_seq=turn.turn_seq,
                    description=(
                        f"Tier 2 semantic classifier flagged {cls_name} "
                        f"(calibrated p={prob:.3f} >= {threshold:.2f})."
                    ),
                    confidence=round(prob, 4),
                    metadata={"class": cls_name, "probability": round(prob, 6)},
                )
            )
        return violations
