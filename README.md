# Resume-Roast 🔥

### Adversarial NLP for Sarcastic Professional Auditing

> An AI-powered resume analyzer that detects corporate buzzwords, scores "cringe factor," and generates witty, constructive roasts of inflated resume language.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Resume-Roast Pipeline                     │
├──────────┬──────────┬──────────┬──────────┬─────────────────────┤
│  Phase 1 │  Phase 2 │  Phase 3 │  Phase 5 │      Phase 6        │
│  Parser  │  Cringe  │  Roast   │   Fact   │     FastAPI          │
│ (PyMuPDF)│ Detector │  Engine  │ Guardrail│    Backend           │
│          │(MiniLM)  │(Groq API)│ (FAISS)  │                     │
├──────────┴──────────┴──────────┴──────────┼─────────────────────┤
│                                            │      Phase 7        │
│            Processing Pipeline             │  Gradio Frontend    │
└────────────────────────────────────────────┴─────────────────────┘
```

## Modules

| Module | Model | Runtime |
|---|---|---|
| **Resume Parser** | PyMuPDF + LangChain | CPU |
| **Cringe Detector** | all-MiniLM-L6-v2 | CPU |
| **Roast Engine** | Llama-3.3-70B via Groq API | API (free tier) |
| **Fact Guardrail** | MiniLM + CrossEncoder + FAISS | CPU |
| **LoRA Fine-Tune** *(optional)* | Llama-3.1-8B + Unsloth | T4 GPU (Colab) |

## Quick Start

```bash
# 1. Clone and setup
git clone <repo-url>
cd resume-roast

# 2. Run setup script (creates venv, installs deps)
.\setup.ps1                    # Windows PowerShell
# OR
chmod +x setup.sh && ./setup.sh  # Linux/Mac

# 3. Add your Groq API key
# Edit .env and set GROQ_API_KEY=<your-key>
# Get free key: https://console.groq.com

# 4. Activate virtual environment
.\venv\Scripts\Activate.ps1    # Windows
# source venv/bin/activate     # Linux/Mac

# 5. Start the API server
uvicorn app.main:app --reload --port 8000

# 6. Start the frontend (separate terminal)
python app/frontend.py
```

## API Usage

```bash
# Health check
curl http://localhost:8000/health

# Roast a resume
curl -X POST http://localhost:8000/roast \
  -F "resume=@path/to/resume.pdf"
```

## Project Structure

```
resume-roast/
├── app/
│   ├── main.py               # FastAPI entry point
│   ├── parser/
│   │   └── resume_parser.py  # PDF parsing module
│   ├── detector/
│   │   └── cringe_detector.py # Buzzword scoring
│   ├── persona/
│   │   └── roast_engine.py   # Roast generation (Groq API)
│   ├── guardrail/
│   │   └── fact_guardrail.py # Anti-hallucination RAG
│   └── frontend.py           # Gradio UI
├── data/
│   ├── raw/                  # Sample resume PDFs
│   ├── processed/            # FAISS index
│   └── logs/                 # Request logs
├── training/
│   ├── finetune_lora.py      # Optional LoRA fine-tuning
│   ├── dataset_prep.py       # Training data
│   ├── evaluate.py           # Evaluation suite
│   └── logs/                 # Training logs
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── setup.ps1
├── .env.example
└── README.md
```

## Testing

```bash
pytest tests/ -v
python training/evaluate.py
```

## License

MIT

---

*Resume-Roast — CS Adversarial NLP Project | 2026*
