# ⚡ Quick Start Guide

Get started with Face Organizer in 5 minutes!

## 1️⃣ Installation (One-Time Setup)

```bash
# Navigate to project directory
cd face-organizer

# Run setup script (automated)
./setup.sh

# Or manual setup:
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 2️⃣ Launch Application

```bash
# Activate virtual environment (if not already active)
source venv/bin/activate

# Start Streamlit app
streamlit run app/main.py
```

Browser will open at `http://localhost:8501`

## 3️⃣ Workflow

### Step 1: Scan Images
- Page: **"1. Scan Images"**
- Enter your photo directory path (e.g., `/Users/yourname/Pictures/Family`)
- Click **"Start Scan"**
- ⏱️ **Time**: ~1-3 minutes per 100 images

### Step 2: Label Faces
- Page: **"2. Label Faces"**
- Label 3-5 clear faces per person
- Enter names like "mom", "dad", "london uncle", etc.
- ⏱️ **Time**: 10-15 minutes

### Step 3: Generate Embeddings
- Page: **"3. Generate Embeddings"**
- Click **"Generate Embeddings"**
- ⏱️ **Time**: ~5-10 minutes for 2700 faces

### Step 4: Auto-Assign
- Page: **"4. Auto-Assign"**
- Settings: K=5, Confidence=0.6 (recommended)
- Click **"Start Classification"**
- ⏱️ **Time**: < 1 minute

### Step 5: Organize
- Page: **"5. Organize Photos"**
- Output directory: `output/` (default)
- Choose "Copy files"
- Click **"Organize Photos"**
- ⏱️ **Time**: 2-5 minutes

## 4️⃣ Results

Check your `output/` directory:

```
output/
├── mom/           (234 photos)
├── dad/           (189 photos)
├── london uncle/  (156 photos)
└── india uncle/   (201 photos)
```

## 🔧 Tips

- **Better Accuracy**: Label 5-10 faces per person instead of just 3
- **Multi-Person Photos**: Photos with multiple people appear in multiple folders
- **Re-run Anytime**: You can re-scan, re-label, and re-organize without losing data
- **Privacy**: Everything runs locally - no internet needed after installation

## ❓ Troubleshooting

### Command not found: streamlit
```bash
# Ensure virtual environment is activated
source venv/bin/activate
```

### No faces detected
- Check image formats (JPEG, PNG supported)
- Ensure photos contain visible faces
- Try with a smaller test directory first

### Low accuracy
- Label more faces per person (aim for 10+)
- Use clear, front-facing faces for labeling
- Lower confidence threshold (try 0.5)

## 📚 Full Documentation

See [README.md](README.md) for complete documentation.
