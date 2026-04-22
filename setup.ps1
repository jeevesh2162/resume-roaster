# Resume-Roast Setup Script (Windows PowerShell)
# Run: .\setup.ps1

Write-Host "============================================" -ForegroundColor Cyan
Write-Host " Resume-Roast: Project Setup" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Create virtual environment
if (-Not (Test-Path "venv")) {
    Write-Host "[1/4] Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
} else {
    Write-Host "[1/4] Virtual environment already exists." -ForegroundColor Green
}

# Activate virtual environment
Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1

# Install dependencies
Write-Host "[3/4] Installing Python dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

# Download spaCy model
Write-Host "[4/4] Downloading spaCy English model..." -ForegroundColor Yellow
python -m spacy download en_core_web_sm

# Copy .env template if needed
if (-Not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host ""
    Write-Host ">>> Created .env file from template." -ForegroundColor Magenta
    Write-Host ">>> IMPORTANT: Edit .env and add your GROQ_API_KEY" -ForegroundColor Magenta
    Write-Host ">>> Get a free key at: https://console.groq.com" -ForegroundColor Magenta
}

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host " Setup complete!" -ForegroundColor Green
Write-Host " Activate env:  .\venv\Scripts\Activate.ps1" -ForegroundColor Green
Write-Host " Run API:       uvicorn app.main:app --reload" -ForegroundColor Green
Write-Host " Run Frontend:  python app/frontend.py" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
