import sys
from pathlib import Path

# Add app to path
sys.path.append(str(Path(__file__).parent.parent))

from app.parser.resume_parser import ResumeParser
from app.detector.cringe_detector import CringeDetector
from app.guardrail.fact_guardrail import FactGuardrail

def test_local():
    print("--- Local Pipeline Test (No API required) ---")
    
    # 1. Generate sample resume if not exists
    resume_path = "data/raw/john_doe_resume.pdf"
    if not Path(resume_path).exists():
        from scratch.create_sample import create_sample_resume
        os.makedirs("data/raw", exist_ok=True)
        create_sample_resume(resume_path)
    
    # 2. Parse
    print("\n[1/3] Testing Parser...")
    parser = ResumeParser()
    parsed = parser.parse_pdf(resume_path)
    print(f"Candidate: {parsed['metadata']['candidate_name']}")
    print(f"Sections found: {list(parsed['sections'].keys())}")
    
    # 3. Detect Cringe
    print("\n[2/3] Testing Cringe Detector...")
    detector = CringeDetector()
    results = detector.analyze_resume(parsed)
    print(f"Overall Cringe Index: {results['overall_cringe_index']}")
    print("Top Cringe Bullet:")
    if results['top_cringe']:
        print(f"  > {results['top_cringe'][0]['text']}")
        print(f"  > Score: {results['top_cringe'][0]['cringe_index']}")
    
    # 4. Guardrail
    print("\n[3/3] Testing Fact Guardrail...")
    guardrail = FactGuardrail()
    chunks = parser.chunk_for_rag(parsed)
    guardrail.build_index(chunks)
    
    test_statement = f"John Doe has experience with Cloud-native platforms."
    verification = guardrail.verify_statement(test_statement)
    print(f"Verifying: '{test_statement}'")
    print(f"Result: {'GROUNDED' if verification['grounded'] else 'NOT GROUNDED'} (Score: {verification['score']:.4f})")
    print(f"Evidence: {verification['evidence'][:100]}...")

if __name__ == "__main__":
    import os
    test_local()
