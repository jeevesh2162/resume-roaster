"""
Roast Engine Module
===================
Generates witty, sarcastic-but-constructive roasts of resume bullets
using Groq API with llama-3.3-70b-versatile. Falls back to
llama-3.1-8b-instant on rate limit errors.

Persona: Brutally honest Reddit r/cscareerquestions mod who roasts
corporate fluff without insulting the person.
"""

import os
import time
import logging
from typing import Optional

from groq import Groq, RateLimitError, APIError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Persona system prompt
# ---------------------------------------------------------------------------

ROAST_SYSTEM_PROMPT = (
    "You are a brutally honest but witty career coach with the dry humor of a "
    "seasoned Reddit r/cscareerquestions moderator. You identify corporate fluff "
    "and empty buzzwords in resumes and respond with sharp, specific, one-to-two "
    "sentence roasts. You are sarcastic, not cruel. You never insult the person — "
    "only the empty language. You always end with a concrete suggestion for "
    "improvement. Keep responses under 3 sentences total."
)

SUMMARY_SYSTEM_PROMPT = (
    "You are a brutally honest career coach who gives concise, witty verdicts on "
    "resumes. Given a list of roasted resume bullets, synthesize them into a 3-sentence "
    "overall verdict. Be specific, sarcastic where warranted, but always end on a "
    "constructive note. Do not repeat individual roasts — give a high-level takeaway."
)

# Keyword blocklist for toxicity check
TOXIC_KEYWORDS = {
    "stupid", "idiot", "moron", "worthless", "pathetic", "loser",
    "dumb", "garbage", "trash", "disgusting", "ugly", "hate",
    "kill", "die", "suicide", "racist", "sexist",
}


class RoastEngine:
    """
    Generates sarcastic, constructive roasts of resume bullets
    via the Groq API (Llama-3.3-70B).
    """

    PRIMARY_MODEL = "llama-3.3-70b-versatile"
    FALLBACK_MODEL = "llama-3.1-8b-instant"
    MAX_RETRIES = 3

    MOCK_ROASTS = [
        "This bullet has more buzzwords than a LinkedIn influencer's bio. It's impressively empty. Improvement: Replace 'spearheaded' with what you actually did.",
        "Generating value is great, but describing it with zero numbers is a bold choice for a resume. Improvement: Add a % or $ sign somewhere before recruiters fall asleep.",
        "You 'leveraged synergies'? I too remember my first corporate buzzword bingo. Improvement: Name the specific tool you used instead of the corporate-speak.",
        "This is so vague it could apply to a Software Engineer or a synchronized swimmer. Improvement: Mention a specific technology like Python or React.",
        "A 'results-driven professional'? We would hope so, otherwise you're just a 'hobbyist'. Improvement: Show the results instead of using the adjective.",
    ]

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Groq client.
        """
        key = api_key or os.getenv("GROQ_API_KEY")
        self.is_mock = False
        
        if not key or key == "your_groq_api_key_here":
            logger.warning("GROQ_API_KEY is missing or using placeholder. Running in MOCK MODE.")
            self.client = None
            self.is_mock = True
        else:
            try:
                self.client = Groq(api_key=key)
                self.active_model = self.PRIMARY_MODEL
                logger.info(f"RoastEngine initialized with model: {self.active_model}")
            except Exception as e:
                logger.error(f"Failed to init Groq client: {e}. Falling back to MOCK MODE.")
                self.is_mock = True

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def roast_bullet(self, bullet: str, context: Optional[dict] = None) -> str:
        """
        Generate a witty roast for a single resume bullet.

        Parameters
        ----------
        bullet : str
            The resume bullet or sentence to roast.
        context : dict, optional
            Additional context: {job_title, company, section}

        Returns
        -------
        str – the roast text (1-2 sentences + improvement tip).
        """
        if self.is_mock:
            import random
            return f"[MOCK] {random.choice(self.MOCK_ROASTS)}"

        user_prompt = self._build_bullet_prompt(bullet, context)

        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.active_model,
                    messages=[
                        {"role": "system", "content": ROAST_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.85,
                    max_tokens=200,
                    top_p=0.9,
                    frequency_penalty=1.15,
                )
                roast = response.choices[0].message.content.strip()

                # Toxicity guard
                if self.toxicity_check(roast):
                    logger.warning(
                        f"Toxicity detected on attempt {attempt + 1}, regenerating..."
                    )
                    if attempt == self.MAX_RETRIES - 1:
                        return (
                            "This bullet could use some work. Consider replacing vague "
                            "language with specific, quantified achievements."
                        )
                    continue

                return roast

            except RateLimitError:
                logger.warning(
                    f"Rate limit hit on {self.active_model}, "
                    f"switching to fallback: {self.FALLBACK_MODEL}"
                )
                self.active_model = self.FALLBACK_MODEL
                time.sleep(1)

            except APIError as e:
                logger.error(f"Groq API error on attempt {attempt + 1}: {e}")
                if "invalid_api_key" in str(e).lower() or "401" in str(e):
                    self.is_mock = True
                    import random
                    return f"[API KEY INVALID] {random.choice(self.MOCK_ROASTS)}"
                
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)  # exponential backoff
                else:
                    import random
                    return f"[FALLBACK] {random.choice(self.MOCK_ROASTS)}"

        import random
        return f"[RETRY EXHAUSTED] {random.choice(self.MOCK_ROASTS)}"

    def roast_resume(self, cringe_analysis: dict) -> dict:
        """
        Roast the top 5 cringe bullets from a CringeDetector analysis.

        Parameters
        ----------
        cringe_analysis : dict
            Output from CringeDetector.analyze_resume()

        Returns
        -------
        dict with keys:
            roasts : list[{bullet, roast, cringe_index}]
            persona : str
            model_used : str
        """
        top_cringe = cringe_analysis.get("top_cringe", [])
        roasts = []

        for item in top_cringe[:5]:
            bullet = item.get("text", "")
            if not bullet:
                continue

            context = {
                "company": item.get("company", ""),
                "section": item.get("section", ""),
            }

            roast_text = self.roast_bullet(bullet, context)
            roasts.append(
                {
                    "bullet": bullet,
                    "roast": roast_text,
                    "cringe_index": item.get("cringe_index", 0.0),
                    "section": item.get("section", ""),
                }
            )

        return {
            "roasts": roasts,
            "persona": "Reddit Mod",
            "model_used": self.active_model,
        }

    def generate_summary_roast(
        self, roasts: list[str], name: str = "Candidate"
    ) -> str:
        """
        Synthesize a 3-sentence overall verdict from individual roast texts.

        Parameters
        ----------
        roasts : list[str]
            Individual roast texts from roast_resume()
        name : str
            Candidate name for personalisation. Defaults to "Candidate".

        Returns
        -------
        str – 3-sentence witty overall verdict.
        """
        if not roasts:
            return (
                f"{name}'s resume is a blank canvas — which is arguably better "
                "than one painted entirely in buzzword grey. "
                "Add quantified achievements and specific technologies to stand out."
            )

        roast_list = "\n".join(f"- {r}" for r in roasts)
        prompt = (
            f"Here are roasts of {name}'s resume bullets:\n\n"
            f"{roast_list}\n\n"
            "Write a 3-sentence overall verdict: witty and specific, not repetitive, "
            "ending with one concrete improvement suggestion."
        )

        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.active_model,
                    messages=[
                        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.8,
                    max_tokens=250,
                    top_p=0.9,
                )
                verdict = response.choices[0].message.content.strip()
                if not self.toxicity_check(verdict):
                    return verdict
                logger.warning("Toxicity in summary verdict, retrying...")

            except (RateLimitError, APIError) as e:
                logger.error(f"Summary roast API error: {e}")
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)

        return (
            f"{name}'s resume reads like a corporate buzzword bingo card. "
            "The good news: that's entirely fixable. "
            "Replace every vague verb with a specific metric and watch recruiters actually read it."
        )

    # ------------------------------------------------------------------
    # Safety
    # ------------------------------------------------------------------

    def toxicity_check(self, text: str) -> bool:
        """
        Simple keyword-based toxicity check.

        Returns True if the text is toxic (and should be regenerated).

        Note: For production, integrate Google Perspective API:
              https://www.perspectiveapi.com/
              Raise NotImplementedError below and swap in the API call.
        """
        text_lower = text.lower()
        for keyword in TOXIC_KEYWORDS:
            if keyword in text_lower:
                return True

        # --- Perspective API stub (future integration) ---
        # raise NotImplementedError(
        #     "Perspective API integration pending. "
        #     "Set PERSPECTIVE_API_KEY and implement requests call here."
        # )

        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_bullet_prompt(
        self, bullet: str, context: Optional[dict]
    ) -> str:
        """Build the user-side prompt for roasting a bullet."""
        parts = [f'Roast this resume bullet: "{bullet}"']
        if context:
            if context.get("company"):
                parts.append(f"(Context: role at {context['company']})")
            if context.get("section"):
                parts.append(f"[Section: {context['section']}]")
        return " ".join(parts)
