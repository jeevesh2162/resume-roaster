"""
Gradio Frontend for Resume-Roast
================================
Provides a premium web interface for users to upload resumes and 
visualize the roast results, cringe scores, and grounding verification.
"""

import os
import gradio as gr
import httpx
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("resume-roast-ui")

API_URL = "http://localhost:8000"

def roast_resume(file):
    """Call the FastAPI backend to roast the uploaded resume."""
    if file is None:
        return gr.update(visible=False), gr.update(visible=False), "Please upload a PDF file."

    try:
        logger.info(f"Uploading file for roast: {file.name}")
        with open(file.name, "rb") as f:
            files = {"resume": (os.path.basename(file.name), f, "application/pdf")}
            response = httpx.post(f"{API_URL}/roast", files=files, timeout=120.0)

        if response.status_code != 200:
            error_msg = response.json().get("detail", "Unknown error")
            return gr.update(visible=False), gr.update(visible=False), f"### ❌ Error\n{error_msg}"

        data = response.json()
        
        # 1. Prepare Score Display (HTML)
        score = data["overall_cringe_index"]
        name = data["candidate_name"]
        
        # Determine color based on cringe score
        # MiniLM scores usually range -1 to 1, but normalized metrics here
        # are averages. typical high cringe > 0.3
        score_color = "#ff4b4b" if score > 0.4 else "#ffa500" if score > 0.1 else "#00e676"
        score_label = "CRITICAL FAILURE" if score > 0.5 else "BEYOND CRINGE" if score > 0.3 else "VAGUE AF" if score > 0.1 else "ALMOST HUMAN"
        
        score_html = f"""
        <div style="background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%); padding: 30px; border-radius: 15px; border-left: 10px solid {score_color}; color: white; margin-bottom: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <p style="text-transform: uppercase; letter-spacing: 2px; margin: 0; opacity: 0.7; font-size: 0.9em;">Analysis for</p>
                    <h1 style="margin: 0; font-size: 2.5em; font-weight: 800;">{name}</h1>
                </div>
                <div style="text-align: right;">
                    <p style="text-transform: uppercase; letter-spacing: 2px; margin: 0; opacity: 0.7; font-size: 0.9em;">Cringe Index</p>
                    <h2 style="margin: 0; font-size: 3.5em; font-weight: 900; color: {score_color};">{score:.2f}</h2>
                    <p style="margin: 0; font-weight: 600; color: {score_color};">{score_label}</p>
                </div>
            </div>
        </div>
        """

        # 2. Prepare Verdict Display
        verdict = data["verdict"]
        verdict_html = f"""
        <div style="background: #121212; padding: 25px; border-radius: 12px; border: 1px solid #333; margin-bottom: 20px;">
             <h3 style="color: #ffa500; margin-top: 0;">👨‍💻 The Mod's Verdict</h3>
             <p style="font-size: 1.2em; line-height: 1.6; font-style: italic; color: #e0e0e0; border-left: 4px solid #ffa500; padding-left: 15px;">
                "{verdict}"
             </p>
        </div>
        """

        # 3. Prepare Individual Roast Cards (Markdown)
        roasts_md = "## 💀 Detailed Roasts\n\n"
        for i, item in enumerate(data["roasts"]):
            bullet = item["bullet"]
            roast = item["roast"]
            grounded = item["verification"]["grounded"]
            grounded_icon = "✅" if grounded else "🛑"
            grounded_text = "Grounded in Fact" if grounded else "Hallucination Alert"
            
            roasts_md += f"### {i+1}. The Offending Bullet\n"
            roasts_md += f"> {bullet}\n\n"
            roasts_md += f"**Roast:** {roast}\n\n"
            roasts_md += f"*Status: {grounded_icon} {grounded_text}*\n\n"
            roasts_md += "---\n\n"

        return gr.update(value=score_html + verdict_html, visible=True), gr.update(value=roasts_md, visible=True), ""

    except Exception as e:
        logger.error(f"UI Error: {e}")
        return gr.update(visible=False), gr.update(visible=False), f"### ❌ Connection Error\nCould not reach the roast backend. Make sure the API server is running on port 8000."

# --- Build Theme ---
theme = gr.themes.Default(
    primary_hue="orange",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Outfit"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#000000",
    block_background_fill="#0b0b0b",
    block_border_width="1px",
    button_primary_background_fill="linear-gradient(90deg, #ff8c00 0%, #ff4b4b 100%)",
    button_primary_background_fill_hover="linear-gradient(90deg, #ff4b4b 0%, #ff8c00 100%)",
)

css = """
.gradio-container { background-color: #000000 !important; }
footer { display: none !important; }
"""

with gr.Blocks(theme=theme, css=css, title="Resume-Roast 🔥") as demo:
    with gr.Row():
        with gr.Column(scale=8):
            gr.Markdown("# 🔥 Resume-Roast")
            gr.Markdown("### Adversarial NLP for Sarcastic Professional Auditing")
        with gr.Column(scale=1):
             gr.Markdown("**v1.0**")

    with gr.Row():
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### 📤 Upload Your Sins")
            file_input = gr.File(label="Resume PDF", file_types=[".pdf"])
            roast_btn = gr.Button("ROAST ME", variant="primary")
            
            with gr.Accordion("Technical Details", open=False):
                gr.Markdown("""
                - **Parser**: PyMuPDF + LangChain
                - **Detector**: all-MiniLM-L6-v2
                - **Engine**: Llama-3.3-70B (Groq)
                - **Guardrail**: FAISS + Cross-Encoder
                """)

        with gr.Column(scale=2):
            output_html = gr.HTML(visible=False)
            output_md = gr.Markdown(visible=False)
            status_msg = gr.Markdown("")

    roast_btn.click(
        fn=roast_resume,
        inputs=file_input,
        outputs=[output_html, output_md, status_msg],
        api_name="roast"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
