"""
FastAPI Backend for Resume-Roast
================================
Ties together the parser, cringe detector, roast engine, and fact guardrail
into a unified REST API.
"""

import os
import logging
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.parser.resume_parser import ResumeParser
from app.detector.cringe_detector import CringeDetector
from app.guardrail.fact_guardrail import FactGuardrail

# ---------------------------------------------------------------------------
# Setup Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("resume-roast")

# ---------------------------------------------------------------------------
# Global State (Models)
# ---------------------------------------------------------------------------
class Pipeline:
    def __init__(self):
        self.parser = None
        self.detector = None
        self.engine = None
        self.guardrail = None
        self.roast_enabled = False

pipeline = Pipeline()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize models on startup
    logger.info("Initializing Resume-Roast Pipeline models...")
    pipeline.parser = ResumeParser()
    pipeline.detector = CringeDetector()
    pipeline.guardrail = FactGuardrail()

    # Try to initialize Roast Engine (requires GROQ_API_KEY)
    try:
        from app.persona.roast_engine import RoastEngine
        pipeline.engine = RoastEngine()
        pipeline.roast_enabled = True
        logger.info("Roast Engine loaded (Groq API connected).")
    except ValueError as e:
        logger.warning(f"Roast Engine DISABLED: {e}")
        logger.warning("Set GROQ_API_KEY in .env to enable AI roasts.")
        pipeline.roast_enabled = False

    logger.info("Pipeline ready.")
    yield

# ---------------------------------------------------------------------------
# FastAPI App Initialization
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Resume-Roast API",
    description="Adversarial NLP for Sarcastic Professional Auditing",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Response Models
# ---------------------------------------------------------------------------
class RoastResponse(BaseModel):
    candidate_name: str
    overall_cringe_index: float
    verdict: str
    roasts: list[dict]
    metadata: dict

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "roast_engine": "enabled" if pipeline.roast_enabled else "disabled (no GROQ_API_KEY)",
    }

@app.post("/roast", response_model=RoastResponse)
async def upload_resume(resume: UploadFile = File(...)):
    """
    Primary endpoint: Upload a PDF resume and get a full roast report.
    """
    if not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # 1. Save uploaded file to a temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await resume.read())
        tmp_path = tmp.name

    try:
        # 2. Parse PDF
        logger.info(f"Parsing resume: {resume.filename}")
        parsed_data = pipeline.parser.parse_pdf(tmp_path)
        candidate_name = parsed_data["metadata"].get("candidate_name", "Unknown")

        # 3. Detect Cringe
        logger.info("Analyzing cringe factors...")
        cringe_results = pipeline.detector.analyze_resume(parsed_data)

        # 4. Build RAG index for fact checking
        logger.info("Building fact guardrail index...")
        chunks = pipeline.parser.chunk_for_rag(parsed_data)
        pipeline.guardrail.build_index(chunks)

        # 5. Generate Roasts (or fallback if no API key)
        if pipeline.roast_enabled:
            logger.info("Generating persona-driven roasts...")
            roast_bundle = pipeline.engine.roast_resume(cringe_results)

            # Fact-check the roasts
            audit_results = pipeline.guardrail.check_consistency(roast_bundle)

            # Generate summary verdict
            roast_texts = [r["roast"] for r in roast_bundle["roasts"]]
            summary_verdict = pipeline.engine.generate_summary_roast(
                roast_texts, name=candidate_name
            )
        else:
            # Fallback: build roast cards from cringe data without LLM
            logger.info("Roast Engine disabled. Using cringe analysis only.")
            fallback_roasts = []
            for item in cringe_results.get("top_cringe", [])[:5]:
                bullet = item.get("text", "")
                ci = item.get("cringe_index", 0)
                fallback_roast = (
                    f"Cringe Index: {ci:.4f}. This bullet scored high on buzzword "
                    f"density and low on concrete impact. Consider replacing vague "
                    f"language with specific, quantified achievements."
                )
                verification = pipeline.guardrail.verify_statement(bullet)
                fallback_roasts.append({
                    "bullet": bullet,
                    "roast": fallback_roast,
                    "verification": verification,
                })

            audit_results = {
                "audit_results": fallback_roasts,
                "hallucination_count": 0,
            }
            summary_verdict = (
                f"{candidate_name}'s resume has an overall cringe index of "
                f"{cringe_results['overall_cringe_index']:.2f}. "
                f"Add your GROQ_API_KEY to .env to unlock AI-powered sarcastic roasts!"
            )

        # 6. Assemble response
        return RoastResponse(
            candidate_name=candidate_name,
            overall_cringe_index=cringe_results["overall_cringe_index"],
            verdict=summary_verdict,
            roasts=audit_results["audit_results"],
            metadata={
                "page_count": parsed_data["metadata"].get("page_count"),
                "bullets_analyzed": cringe_results["total_bullets_analyzed"],
                "hallucination_count": audit_results["hallucination_count"],
                "roast_engine": "groq" if pipeline.roast_enabled else "fallback",
            },
        )

    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# ---------------------------------------------------------------------------
# CLI Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
