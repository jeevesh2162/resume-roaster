"""
Cringe Detector Module
======================
Scores resume bullets on a Buzzword Density vs. Impact axis
using **pure semantic embeddings** from sentence-transformers.

Detection is entirely embedding-geometry-based:
  • Anchor phrases are embedded once at init → centroid vectors.
  • Every input text is embedded and compared via cosine similarity.
  • No regex, no keyword lists, no string matching anywhere.

Each bullet receives:
  - buzzword_score:  cosine similarity to buzzword centroid
  - impact_score:    cosine similarity to impact centroid
  - cringe_index:    buzzword_score − impact_score (positive = cliché-heavy)
  - closest_buzzword / closest_impact: nearest anchor for explainability
  - embedding:       raw vector for downstream clustering
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# spaCy sentencizer (lazy-loaded to avoid import cost when not needed)
# ---------------------------------------------------------------------------
_nlp = None


def _get_sentencizer():
    """Return a lightweight spaCy pipeline with only a sentencizer."""
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.blank("en")
        _nlp.add_pipe("sentencizer")
    return _nlp


class CringeDetector:
    """
    Embeds resume bullets and scores them against buzzword vs. impact
    anchor sets using cosine similarity.  All scoring flows through
    embedding geometry only — no string matching, no hardcoded phrase
    look-ups.
    """

    # ------------------------------------------------------------------
    # Anchor sets: canonical examples of buzzword fluff vs. real impact
    # ------------------------------------------------------------------

    BUZZWORD_ANCHORS = [
        "synergized cross-functional stakeholders",
        "leveraged best-in-class solutions",
        "thought leader with proven track record",
        "results-driven team player",
        "passionate about disrupting the space",
        "dynamic self-starter with excellent communication skills",
        "utilized cutting-edge methodologies to drive value",
    ]

    IMPACT_ANCHORS = [
        "reduced latency by 40% through cache optimization",
        "led migration of 2M user records with zero downtime",
        "cut infrastructure cost by $200K annually",
        "shipped feature used by 500K daily active users",
        "improved model accuracy from 74% to 91% on test set",
        "automated pipeline saving 120 engineering hours per month",
    ]

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the cringe detector with sentence-transformers.

        Parameters
        ----------
        model_name : str, optional
            Sentence-transformer model to use.  When *None* the class
            auto-selects based on hardware:
              • GPU available  → ``answerdotai/ModernBERT-base``
              • CPU only       → ``all-MiniLM-L6-v2``
        """
        # ---- Device detection & model selection --------------------------
        if model_name is not None:
            chosen_model = model_name
        elif torch.cuda.is_available():
            chosen_model = "answerdotai/ModernBERT-base"
            logger.info("CUDA detected — using ModernBERT-base.")
        else:
            chosen_model = "all-MiniLM-L6-v2"
            logger.info("CPU-only environment — using all-MiniLM-L6-v2.")

        # Attempt to load the primary choice; fall back to MiniLM on error
        try:
            self.model = SentenceTransformer(chosen_model)
        except Exception as exc:  # noqa: BLE001
            fallback = "all-MiniLM-L6-v2"
            logger.warning(
                "Failed to load '%s' (%s). Falling back to '%s'.",
                chosen_model, exc, fallback,
            )
            self.model = SentenceTransformer(fallback)
            chosen_model = fallback

        self.model_name = chosen_model

        # ---- Pre-compute anchor embeddings (once, cached) ----------------
        self._buzzword_embs = self.model.encode(
            self.BUZZWORD_ANCHORS, convert_to_numpy=True, normalize_embeddings=True,
        )
        self._impact_embs = self.model.encode(
            self.IMPACT_ANCHORS, convert_to_numpy=True, normalize_embeddings=True,
        )

        # Centroid vectors (unit-normalised mean of each anchor set)
        self.buzzword_centroid = np.mean(self._buzzword_embs, axis=0)
        self.buzzword_centroid /= np.linalg.norm(self.buzzword_centroid)

        self.impact_centroid = np.mean(self._impact_embs, axis=0)
        self.impact_centroid /= np.linalg.norm(self.impact_centroid)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_bullet(self, text: str) -> dict:
        """
        Score a single bullet or sentence.

        Returns
        -------
        dict
            text            – original text
            buzzword_score  – cosine sim to buzzword centroid
            impact_score    – cosine sim to impact centroid
            cringe_index    – buzzword_score − impact_score
            closest_buzzword – nearest buzzword anchor (explainability)
            closest_impact   – nearest impact anchor (explainability)
            embedding        – raw embedding vector (list[float])
        """
        emb = self.model.encode(
            [text], convert_to_numpy=True, normalize_embeddings=True,
        )[0]

        buzzword_score = float(np.dot(emb, self.buzzword_centroid))
        impact_score = float(np.dot(emb, self.impact_centroid))
        cringe_index = buzzword_score - impact_score

        # Per-anchor similarities for explainability
        buzz_sims = self._buzzword_embs @ emb  # shape (n_anchors,)
        impact_sims = self._impact_embs @ emb

        closest_buzzword = self.BUZZWORD_ANCHORS[int(np.argmax(buzz_sims))]
        closest_impact = self.IMPACT_ANCHORS[int(np.argmax(impact_sims))]

        return {
            "text": text,
            "buzzword_score": round(buzzword_score, 4),
            "impact_score": round(impact_score, 4),
            "cringe_index": round(cringe_index, 4),
            "closest_buzzword": closest_buzzword,
            "closest_impact": closest_impact,
            "embedding": emb.tolist(),
        }

    def score_sentence_level(self, text: str) -> list[dict]:
        """
        Split *text* into sentences (spaCy sentencizer) and score each
        one individually with :meth:`score_bullet`.

        Useful for the SUMMARY section which isn't pre-split into bullets.

        Returns
        -------
        list[dict]
            Per-sentence score dicts sorted by cringe_index descending.
        """
        nlp = _get_sentencizer()
        doc = nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

        scored = [self.score_bullet(s) for s in sentences]
        scored.sort(key=lambda d: d["cringe_index"], reverse=True)
        return scored

    def analyze_resume(self, parsed_dict: dict) -> dict:
        """
        Score every bullet in EXPERIENCE and every sentence in SUMMARY.

        Parameters
        ----------
        parsed_dict : dict
            Output from ``ResumeParser.parse_pdf()``.

        Returns
        -------
        dict
            top_cringe           – top 5 bullets by cringe_index (desc)
            top_impact           – bottom 5 bullets by cringe_index (asc)
            section_scores       – {section_name: mean_cringe_index}
            overall_cringe_index – float
            embedding_map        – {bullet_text: embedding_vector}
            total_bullets_analyzed – int  (kept for downstream compat)
        """
        sections = parsed_dict.get("sections", {})
        all_scores: list[dict] = []
        section_scores: dict[str, list[float]] = {}
        embedding_map: dict[str, list[float]] = {}

        # -- EXPERIENCE bullets --------------------------------------------
        experience = sections.get("EXPERIENCE", [])
        if isinstance(experience, list):
            for entry in experience:
                for bullet in entry.get("bullets", []):
                    score = self.score_bullet(bullet)
                    score["section"] = "EXPERIENCE"
                    score["company"] = entry.get("company", "")
                    all_scores.append(score)
                    section_scores.setdefault("EXPERIENCE", []).append(
                        score["cringe_index"],
                    )
                    embedding_map[bullet] = score["embedding"]

        # -- SUMMARY (sentence-level) -------------------------------------
        summary = sections.get("SUMMARY", "")
        if isinstance(summary, str) and summary.strip():
            sentence_scores = self.score_sentence_level(summary)
            for score in sentence_scores:
                score["section"] = "SUMMARY"
                score["company"] = ""
                all_scores.append(score)
                section_scores.setdefault("SUMMARY", []).append(
                    score["cringe_index"],
                )
                embedding_map[score["text"]] = score["embedding"]

        # -- SKILLS (if present) -------------------------------------------
        skills = sections.get("SKILLS", "")
        if isinstance(skills, str) and skills.strip():
            skill_items = [
                s.strip()
                for s in skills.replace("\n", ",").split(",")
                if len(s.strip()) > 10  # skip trivially short items
            ]
            for item in skill_items:
                score = self.score_bullet(item)
                score["section"] = "SKILLS"
                score["company"] = ""
                all_scores.append(score)
                section_scores.setdefault("SKILLS", []).append(
                    score["cringe_index"],
                )
                embedding_map[item] = score["embedding"]

        # -- Aggregation ---------------------------------------------------
        sorted_by_cringe = sorted(
            all_scores, key=lambda x: x["cringe_index"], reverse=True,
        )

        section_avgs = {
            sec: round(sum(vals) / len(vals), 4)
            for sec, vals in section_scores.items()
            if vals
        }

        all_cringe_values = [s["cringe_index"] for s in all_scores]
        overall = (
            round(sum(all_cringe_values) / len(all_cringe_values), 4)
            if all_cringe_values
            else 0.0
        )

        return {
            "top_cringe": sorted_by_cringe[:5],
            "top_impact": sorted_by_cringe[-5:][::-1] if len(sorted_by_cringe) >= 5 else sorted_by_cringe[::-1],
            "section_scores": section_avgs,
            "overall_cringe_index": overall,
            "embedding_map": embedding_map,
            "total_bullets_analyzed": len(all_scores),
        }

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------

    def cluster_bullets(self, parsed_dict: dict, n_clusters: int = 3) -> dict:
        """
        Cluster all bullet embeddings from a resume analysis.

        Runs KMeans with *n_clusters* clusters and labels each cluster as
        ``"cliché-heavy"``, ``"neutral"``, or ``"impact-driven"`` based on
        the mean ``cringe_index`` of its members.

        Parameters
        ----------
        parsed_dict : dict
            Output from ``ResumeParser.parse_pdf()``.
        n_clusters : int
            Number of KMeans clusters (default 3).

        Returns
        -------
        dict
            ``{cluster_id: {label, bullets: [str], mean_cringe_index}}``
        """
        analysis = self.analyze_resume(parsed_dict)
        embedding_map = analysis["embedding_map"]

        if not embedding_map:
            return {}

        texts = list(embedding_map.keys())
        embeddings = np.array(list(embedding_map.values()))

        # Guard against fewer texts than clusters
        effective_k = min(n_clusters, len(texts))
        km = KMeans(n_clusters=effective_k, random_state=42, n_init=10)
        labels = km.fit_predict(embeddings)

        # Map each bullet text to its cringe_index from the analysis
        all_scored = (
            analysis["top_cringe"]
            + analysis["top_impact"]
        )
        # Build a lookup from text → cringe_index (use embedding_map keys order)
        # Re-score quickly: dot with centroids is cheap
        cringe_lookup: dict[str, float] = {}
        for text, emb_vec in embedding_map.items():
            emb_arr = np.array(emb_vec)
            buzz = float(np.dot(emb_arr, self.buzzword_centroid))
            imp = float(np.dot(emb_arr, self.impact_centroid))
            cringe_lookup[text] = buzz - imp

        clusters: dict[int, dict] = {}
        for cid in range(effective_k):
            member_mask = labels == cid
            member_texts = [texts[i] for i in range(len(texts)) if member_mask[i]]
            member_cringes = [cringe_lookup[t] for t in member_texts]
            mean_ci = float(np.mean(member_cringes)) if member_cringes else 0.0

            # Label based on mean cringe_index thresholds
            if mean_ci > 0.02:
                label = "cliché-heavy"
            elif mean_ci < -0.02:
                label = "impact-driven"
            else:
                label = "neutral"

            clusters[cid] = {
                "label": label,
                "bullets": member_texts,
                "mean_cringe_index": round(mean_ci, 4),
            }

        return clusters

    # ------------------------------------------------------------------
    # Contrastive loss utility (for Phase 4 LoRA fine-tuning)
    # ------------------------------------------------------------------

    @staticmethod
    def contrastive_loss(
        anchor_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_emb: torch.Tensor,
        margin: float = 0.5,
    ) -> torch.Tensor:
        """
        Compute triplet contrastive loss.

        The loss encourages the anchor to be closer to the positive
        (same class) than the negative (different class) by at least
        ``margin``.

        Parameters
        ----------
        anchor_emb : Tensor of shape (batch, dim)
        positive_emb : Tensor of shape (batch, dim)
        negative_emb : Tensor of shape (batch, dim)
        margin : float, default 0.5

        Returns
        -------
        Scalar loss tensor.
        """
        pos_dist = 1 - F.cosine_similarity(anchor_emb, positive_emb, dim=-1)
        neg_dist = 1 - F.cosine_similarity(anchor_emb, negative_emb, dim=-1)
        loss = torch.clamp(pos_dist - neg_dist + margin, min=0.0)
        return loss.mean()
