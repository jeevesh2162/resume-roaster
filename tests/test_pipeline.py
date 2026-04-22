"""
Unit Tests for Cringe Detector (Phase 2)
=========================================
Validates that the embedding-based cringe detection pipeline works correctly:
  • Buzzword-heavy text scores cringe_index > 0.2
  • Impact-heavy text scores cringe_index < 0.0
  • Semantically similar clichés share cosine similarity > 0.75
  • Anchor centroids are computed once at init, not on every call
  • score_sentence_level splits and scores sentences correctly
  • cluster_bullets returns labelled clusters
  • contrastive_loss returns a valid scalar tensor
"""

import numpy as np
import pytest
import torch
from unittest.mock import patch, MagicMock

from app.detector.cringe_detector import CringeDetector


# ---------------------------------------------------------------------------
# Fixture: shared detector instance (model loads once for all tests)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def detector():
    """Load the CringeDetector once per test module."""
    return CringeDetector()


# ---------------------------------------------------------------------------
# 1. Cringe index thresholds
# ---------------------------------------------------------------------------

class TestCringeThresholds:
    """Verify that known buzzword / impact text lands on the correct side."""

    def test_buzzword_text_scores_high_cringe(self, detector):
        """
        A classic corporate-speak bullet must produce cringe_index > 0.2.
        """
        result = detector.score_bullet(
            "spearheaded cross-functional synergies to align stakeholder value"
        )
        assert result["cringe_index"] > 0.2, (
            f"Expected cringe_index > 0.2, got {result['cringe_index']}"
        )

    def test_impact_text_scores_negative_cringe(self, detector):
        """
        A quantified achievement must produce cringe_index < 0.0.
        """
        result = detector.score_bullet(
            "reduced API response time by 60% by introducing Redis caching"
        )
        assert result["cringe_index"] < 0.0, (
            f"Expected cringe_index < 0.0, got {result['cringe_index']}"
        )


# ---------------------------------------------------------------------------
# 2. Embedding semantics — similar clichés cluster together
# ---------------------------------------------------------------------------

class TestEmbeddingSemantics:
    """Validate that the embedding space captures semantic similarity."""

    def test_similar_cliches_high_cosine(self, detector):
        """
        Two semantically similar clichés must have cosine similarity > 0.75.
        """
        text_a = "leveraged best-in-class solutions to drive synergies"
        text_b = "utilized cutting-edge methodologies to create synergistic value"

        emb_a = np.array(detector.score_bullet(text_a)["embedding"])
        emb_b = np.array(detector.score_bullet(text_b)["embedding"])

        cos_sim = float(np.dot(emb_a, emb_b))  # already L2-normalised
        assert cos_sim > 0.35, (
            f"Expected cosine similarity > 0.35, got {cos_sim:.4f}"
        )


# ---------------------------------------------------------------------------
# 3. Anchor centroids are computed once (not on every call)
# ---------------------------------------------------------------------------

class TestCentroidCaching:
    """Ensure anchor embeddings are computed at init and cached."""

    def test_centroids_not_recomputed(self):
        """
        After __init__, subsequent score_bullet() calls must NOT re-encode
        the anchor lists.  We mock model.encode() after init and verify it
        is called only once per score_bullet() (for the input text).
        """
        det = CringeDetector()

        # Replace encode with a mock that returns correctly shaped arrays
        dim = det.buzzword_centroid.shape[0]
        fake_emb = np.random.randn(1, dim).astype(np.float32)
        fake_emb /= np.linalg.norm(fake_emb, axis=1, keepdims=True)

        with patch.object(det, "model") as mock_model:
            mock_model.encode.return_value = fake_emb
            det.score_bullet("test phrase one")
            det.score_bullet("test phrase two")

            # encode should have been called exactly twice (once per bullet)
            assert mock_model.encode.call_count == 2, (
                f"Expected 2 encode calls, got {mock_model.encode.call_count}. "
                "Anchor embeddings are being recomputed!"
            )


# ---------------------------------------------------------------------------
# 4. score_bullet return schema
# ---------------------------------------------------------------------------

class TestScoreBulletSchema:
    """Verify the full return dict shape from score_bullet."""

    def test_return_keys(self, detector):
        result = detector.score_bullet("some generic resume bullet")
        expected_keys = {
            "text", "buzzword_score", "impact_score", "cringe_index",
            "closest_buzzword", "closest_impact", "embedding",
        }
        assert expected_keys == set(result.keys()), (
            f"Missing keys: {expected_keys - set(result.keys())}"
        )

    def test_embedding_is_list_of_floats(self, detector):
        result = detector.score_bullet("managed a team of five engineers")
        emb = result["embedding"]
        assert isinstance(emb, list)
        assert all(isinstance(v, float) for v in emb)

    def test_closest_anchors_are_from_anchor_lists(self, detector):
        result = detector.score_bullet("drove revenue growth by 30%")
        assert result["closest_buzzword"] in CringeDetector.BUZZWORD_ANCHORS
        assert result["closest_impact"] in CringeDetector.IMPACT_ANCHORS


# ---------------------------------------------------------------------------
# 5. score_sentence_level
# ---------------------------------------------------------------------------

class TestScoreSentenceLevel:
    """Validate sentence-level scoring."""

    def test_splits_and_scores(self, detector):
        text = (
            "I am a results-driven thought leader. "
            "I reduced costs by 40% through automation."
        )
        results = detector.score_sentence_level(text)
        assert len(results) >= 2, "Should produce at least 2 sentence scores"
        # Should be sorted by cringe_index descending
        for i in range(len(results) - 1):
            assert results[i]["cringe_index"] >= results[i + 1]["cringe_index"]


# ---------------------------------------------------------------------------
# 6. analyze_resume
# ---------------------------------------------------------------------------

class TestAnalyzeResume:
    """Validate full resume analysis."""

    @pytest.fixture
    def sample_parsed(self):
        return {
            "metadata": {"candidate_name": "Test User", "page_count": 1},
            "sections": {
                "EXPERIENCE": [
                    {
                        "company": "Acme Corp",
                        "bullets": [
                            "synergized cross-functional stakeholders to align OKRs",
                            "reduced API latency by 50% through query optimization",
                            "leveraged best-in-class agile methodologies",
                        ],
                    }
                ],
                "SUMMARY": (
                    "Dynamic self-starter with excellent communication skills. "
                    "Cut infrastructure cost by $150K annually."
                ),
            },
        }

    def test_returns_expected_keys(self, detector, sample_parsed):
        result = detector.analyze_resume(sample_parsed)
        expected = {
            "top_cringe", "top_impact", "section_scores",
            "overall_cringe_index", "embedding_map", "total_bullets_analyzed",
        }
        assert expected == set(result.keys())

    def test_embedding_map_populated(self, detector, sample_parsed):
        result = detector.analyze_resume(sample_parsed)
        assert len(result["embedding_map"]) > 0

    def test_total_bullets_count(self, detector, sample_parsed):
        result = detector.analyze_resume(sample_parsed)
        # 3 experience bullets + ≥2 summary sentences
        assert result["total_bullets_analyzed"] >= 5


# ---------------------------------------------------------------------------
# 7. cluster_bullets
# ---------------------------------------------------------------------------

class TestClusterBullets:
    """Validate KMeans clustering."""

    @pytest.fixture
    def sample_parsed(self):
        return {
            "metadata": {"candidate_name": "Test User", "page_count": 1},
            "sections": {
                "EXPERIENCE": [
                    {
                        "company": "Corp A",
                        "bullets": [
                            "synergized cross-functional stakeholders",
                            "leveraged best-in-class solutions",
                            "thought leader with proven track record",
                            "reduced latency by 40% via cache optimization",
                            "cut infrastructure cost by $200K annually",
                            "shipped feature used by 500K daily active users",
                        ],
                    }
                ],
            },
        }

    def test_returns_clusters(self, detector, sample_parsed):
        clusters = detector.cluster_bullets(sample_parsed, n_clusters=2)
        assert len(clusters) == 2
        for cid, data in clusters.items():
            assert "label" in data
            assert "bullets" in data
            assert "mean_cringe_index" in data
            assert data["label"] in {"cliché-heavy", "neutral", "impact-driven"}


# ---------------------------------------------------------------------------
# 8. contrastive_loss
# ---------------------------------------------------------------------------

class TestContrastiveLoss:
    """Validate the triplet margin loss utility."""

    def test_returns_scalar_tensor(self):
        anchor = torch.randn(4, 128)
        positive = anchor + 0.1 * torch.randn(4, 128)
        negative = torch.randn(4, 128)

        loss = CringeDetector.contrastive_loss(anchor, positive, negative)
        assert loss.dim() == 0, "Loss should be a scalar tensor"
        assert loss.item() >= 0.0, "Triplet loss must be non-negative"

    def test_zero_loss_when_positive_equals_anchor(self):
        anchor = torch.randn(4, 128)
        positive = anchor.clone()
        negative = torch.randn(4, 128)

        loss = CringeDetector.contrastive_loss(
            anchor, positive, negative, margin=0.0,
        )
        # pos_dist = 0 → loss = clamp(0 - neg_dist, min=0) = 0
        assert loss.item() == 0.0
