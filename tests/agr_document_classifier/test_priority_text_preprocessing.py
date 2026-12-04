"""Regression test for SCRUM-7002.

``classify_documents`` in the priority classifier embedded the raw title+abstract,
while training (``_build_feature_matrix``) embeds ``remove_stopwords(text).lower()``.
BioWordVec is lowercase and the embedding splits on whitespace, so at classify time
capitalized words and words with attached punctuation were silently dropped and the
model saw features shaped differently from its training data.

The test pins the invariant: classify-time and train-time features for the same
document are identical.
"""

import numpy as np
from gensim.models import KeyedVectors

from agr_document_classifier import agr_priority_classifier_balanced as prio


class _IdentityClassifier:
    """Records the feature matrix it is asked to predict on."""

    def __init__(self):
        self.X = None

    def predict(self, X):
        self.X = X
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.tile([1.0, 0.0, 0.0], (len(X), 1))


def _toy_embeddings():
    kv = KeyedVectors(vector_size=3)
    words = ["zebrafish", "mutant", "heart", "regeneration", "notch"]
    kv.add_vectors(words, np.eye(5, 3) + np.arange(5)[:, None])
    return kv


def test_classify_features_match_training_features(tmp_path):
    for label in ("priority_1", "priority_2", "priority_3"):
        (tmp_path / label).mkdir()
    text = "title|Zebrafish Mutant shows Heart regeneration.\nabstract|The Notch, pathway in zebrafish.\n"
    (tmp_path / "priority_1" / "AGRKB_1.txt").write_text(text)
    kv = _toy_embeddings()

    X_train, _ = prio._build_feature_matrix(kv, str(tmp_path), False, False, False)

    clf = _IdentityClassifier()
    _, _, _, valid = prio.classify_documents(str(tmp_path / "priority_1"),
                                             embedding_model=kv, classifier_model=clf)

    assert valid == [True]
    np.testing.assert_allclose(clf.X, X_train)
