from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os

def create_sample_resume(output_path):
    c = canvas.Canvas(output_path, pagesize=letter)
    width, height = letter

    # Header
    c.setFont("Helvetica-Bold", 24)
    c.drawCentredString(width / 2.0, height - 50, "John Doe")
    
    c.setFont("Helvetica", 12)
    c.drawCentredString(width / 2.0, height - 70, "San Francisco, CA | john.doe@email.com | 555-0199")
    
    # Summary
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 100, "PROFESSIONAL SUMMARY")
    c.setFont("Helvetica", 11)
    text = (
        "Results-driven Software Engineer with 8+ years of experience in leveraging "
        "best-in-class solutions to synergize cross-functional stakeholders. "
        "Thought leader with a proven track record of spearheading transformative "
        "digital initiatives across the organization."
    )
    # Simple line wrapping
    y = height - 115
    for line in [text[i:i+90] for i in range(0, len(text), 90)]:
        c.drawString(50, y, line)
        y -= 15

    # Experience
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y - 10, "EXPERIENCE")
    y -= 30
    
    # Job 1
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Senior Software Engineer at TechGiant Corp")
    c.setFont("Helvetica-Oblique", 11)
    c.drawRightString(width - 50, y, "Jan 2020 – Present")
    y -= 15
    
    c.setFont("Helvetica", 11)
    bullets = [
        "Spearheaded the development of a cloud-native platform to optimize synergies.",
        "Utilized cutting-edge technologies to drive organizational growth and innovation.",
        "Collaborated with various stakeholders to align deliverables with strategic goals.",
        "Improved system performance significantly by leveraging agile methodologies."
    ]
    for bullet in bullets:
        c.drawString(60, y, "• " + bullet)
        y -= 15
        
    y -= 10
    # Job 2
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Software Developer @ Startup Inc")
    c.setFont("Helvetica-Oblique", 11)
    c.drawRightString(width - 50, y, "Jun 2016 – Dec 2019")
    y -= 15
    
    c.setFont("Helvetica", 11)
    bullets = [
        "Designed and implemented scalable backend services using Python and Java.",
        "Reduced latency by 40% through cache optimization and SQL tuning.", # Some real impact
        "Participated in daily standups and contributed to code reviews.",
        "Evangelized best practices to ensure code quality and maintainability."
    ]
    for bullet in bullets:
        c.drawString(60, y, "• " + bullet)
        y -= 15

    # Skills
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y - 10, "SKILLS")
    y -= 25
    c.setFont("Helvetica", 11)
    skills = "Python, Java, AWS, Kubernetes, Distributed Systems, Microservices, Agile, Synergizing, Thought Leadership"
    c.drawString(50, y, skills)

    c.save()
    print(f"Sample resume created at: {output_path}")

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    create_sample_resume("data/raw/john_doe_resume.pdf")
