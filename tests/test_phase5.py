"""Tests for Phase 5 pure-Python TF-IDF and Sparse Multinomial LR."""

import unittest

from src.features.tfidf_features import TfidfVectorizerLite, extract_meta_features
from src.models.task_a import SparseMultinomialLR


class TestPhase5(unittest.TestCase):
    def test_tfidf_and_lr_fit_predict(self) -> None:
        texts = [
            "your otp is 1234 do not share",
            "balance tk 500 successful",
            "send bkash pin and otp now",
            "bhul transfer pin bolen",
            "you won 5 lakh taka prize click",
            "congratulations winner cashback claim",
        ]
        labels = [0, 0, 1, 1, 2, 2]
        vec = TfidfVectorizerLite(max_features=500, min_df=1).fit(texts)
        X = [vec.transform_row(t, extract_meta_features({"clean_text": t})) for t in texts]
        clf = SparseMultinomialLR(n_classes=3, lr=0.4, epochs=30).fit(X, labels)
        pred, probs = clf.predict_row(vec.transform_row("send bkash pin now"))
        self.assertEqual(pred, 1)
        self.assertAlmostEqual(sum(probs), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
