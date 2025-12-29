# 📸 Face Organizer

> Local-first, privacy-focused photo organization using face recognition

Automatically organize your personal photo collection by detecting and recognizing faces. Everything runs **100% locally** on your machine with **no cloud services** or **external APIs**.

## 🌟 Features

- **Local Processing**: All face detection and recognition happens on your device
- **Privacy First**: Your photos never leave your computer
- **Apple Silicon Optimized**: Uses Metal Performance Shaders (MPS) for fast processing on M1/M2/M3 Macs
- **Semi-Supervised Learning**: Label a few faces, AI learns and labels the rest
- **Multi-Person Photos**: Automatically handles photos with multiple people
- **Simple Web UI**: Clean Streamlit interface accessible in your browser

## 🎯 How It Works

1. **Scan Images** → Detect all faces in your photo collection using MTCNN
2. **Label Faces** → Manually label a few example faces for each person
3. **Generate Embeddings** → Convert faces to 512-D mathematical representations using FaceNet
4. **Auto-Assign** → KNN classifier learns from your labels and assigns labels to remaining faces
5. **Organize** → Creates folders per person and copies images (handles multi-person photos)

## 🧠 Architecture

### Face Detection
- **MTCNN** (Multi-task Cascaded Convolutional Networks)
- Detects multiple faces per image
- Handles various face angles and lighting conditions

### Face Recognition
- **FaceNet** (InceptionResnetV1 pre-trained on VGGFace2)
- Generates 512-dimensional face embeddings
- High accuracy with minimal labeled examples

### Classification
- **K-Nearest Neighbors (KNN)**
- Semi-supervised learning approach
- Configurable confidence threshold

## 🔧 System Requirements

### Hardware
- **macOS** with Apple Silicon (M1/M2/M3) or Intel
- **16GB RAM** recommended for large photo collections
- **~5GB free disk space** (for models and temporary data)

### Software
- **Python 3.10+**
- **pip** or **conda**

## 📦 Installation

### 1. Clone or Download This Repository

```bash
cd /path/to/your/projects
# If you have this as a zip, extract it
# If cloning: git clone <repo-url> face-organizer
cd face-organizer
```

### 2. Create Virtual Environment

```bash
# Using venv (recommended)
python -m venv venv
source venv/bin/activate  # On macOS/Linux

# Or using conda
conda create -n face-organizer python=3.10
conda activate face-organizer
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Expected installation time**: 2-5 minutes depending on your internet speed.

### 4. Verify Installation

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

You should see: `MPS available: True` (on Apple Silicon)

## 🚀 Quick Start

### 1. Launch the Application

```bash
streamlit run app/main.py
```

The web interface will automatically open in your browser at `http://localhost:8501`

### 2. Scan Your Photos

1. Go to **"1. Scan Images"** page
2. Enter the path to your photo directory (e.g., `/Users/yourname/Pictures/Family`)
3. Click **"Start Scan"**
4. Wait for face detection to complete (progress bar will show status)

**Expected time**: ~30-90 minutes for 2700 images

### 3. Label Example Faces

1. Go to **"2. Label Faces"** page
2. You'll see detected faces in a grid
3. For each person, label 3-5 example faces:
   - Type their name (e.g., "london uncle", "mom", "india uncle")
   - Click "Save"
4. Label at least 3-5 faces per person you want to recognize

**Tip**: Start with faces that are clear and front-facing for best results.

### 4. Generate Embeddings

1. Go to **"3. Generate Embeddings"** page
2. Click **"Generate Embeddings"**
3. This converts all faces to mathematical representations

**Expected time**: 5-10 minutes for 2700 faces

### 5. Auto-Assign Labels

1. Go to **"4. Auto-Assign"** page
2. Adjust settings:
   - **K (Neighbors)**: 5 is usually good (higher = more conservative)
   - **Confidence**: 0.6 recommended (lower = more assignments but less accurate)
3. Click **"Start Classification"**
4. The AI will label remaining faces based on your examples

### 6. Organize Photos

1. Go to **"5. Organize Photos"** page
2. Choose output directory (default: `output/`)
3. Select "Copy" (keeps originals) or "Move" (removes originals)
4. Click **"Organize Photos"**

**Result**: You'll get folders like:

```
output/
├── london uncle/        (234 images)
├── india uncle/         (189 images)
├── mom/                 (445 images)
└── dad/                 (312 images)
```

**Note**: If a photo has multiple people, it will be copied to multiple folders!

## 📊 Performance & Expectations

### Tested Configuration
- **Hardware**: M2 Pro, 16GB RAM
- **Dataset**: 2700 images (~25GB)

### Expected Timings
| Step | Time |
|------|------|
| Face Detection | 30-90 minutes |
| Labeling (manual) | 10-20 minutes |
| Embedding Generation | 5-10 minutes |
| Classification | < 1 minute |
| Organization | 2-5 minutes |

### Accuracy
- **With 5 labeled faces per person**: ~85-95% accuracy
- **With 10 labeled faces per person**: ~90-97% accuracy
- **Confidence threshold 0.6**: Good balance between coverage and accuracy

## 🔒 Privacy Guarantees

- ✅ **All processing happens locally** on your machine
- ✅ **No internet connection required** (after installation)
- ✅ **No data sent to cloud services**
- ✅ **No external APIs used**
- ✅ **Your photos never leave your computer**
- ✅ **Open source** - verify the code yourself!

## 📁 Project Structure

```
face-organizer/
├── app/
│   ├── main.py              # Streamlit UI
│   ├── scan.py              # Image scanning & face detection
│   ├── embeddings.py        # Face embedding generation
│   ├── labeling.py          # Label management
│   ├── classify.py          # KNN classification
│   └── organize.py          # Folder organization
├── data/
│   ├── faces.pkl            # Detected faces & metadata
│   ├── labels.json          # Manual labels
│   └── face_crops/          # (optional) face thumbnails
├── output/                  # Organized photos (created after step 5)
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── LICENSE                 # MIT License
└── .gitignore             # Git ignore rules
```

## 🛠️ Troubleshooting

### "MPS available: False" on Apple Silicon

```bash
# Update PyTorch for Apple Silicon support
pip install --upgrade torch torchvision
```

### Out of Memory Errors

- **Reduce batch size**: Edit `embeddings.py` and reduce batch processing
- **Process fewer images**: Start with a smaller subset
- **Close other applications**: Free up RAM

### Poor Classification Results

- **Label more faces**: Add 5-10 examples per person
- **Lower confidence threshold**: Try 0.5 instead of 0.6
- **Check face quality**: Ensure labeled faces are clear and well-lit

### Slow Performance

- **Ensure MPS is active**: Check device in console output
- **CPU fallback**: If MPS unavailable, processing will be slower
- **Reduce image count**: Test with a smaller directory first

## 🤝 Contributing

This project is open source! Contributions welcome:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 Technical Details

### Models Used
- **MTCNN**: Face detection and alignment
- **InceptionResnetV1**: Face recognition (VGGFace2 weights)
- **KNN**: Classification with distance weighting

### Data Storage
- **faces.pkl**: Joblib-serialized face data (crops + metadata)
- **labels.json**: User-assigned labels (face_id → label mapping)
- **Embeddings**: Stored as numpy arrays within faces.pkl

### Dependencies
- `facenet-pytorch`: Face detection and recognition models
- `torch`: Deep learning framework with MPS support
- `streamlit`: Web UI framework
- `scikit-learn`: KNN classifier
- `Pillow`: Image processing
- `joblib`: Data serialization

## 📜 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **FaceNet**: [facenet-pytorch](https://github.com/timesler/facenet-pytorch) by Tim Esler
- **MTCNN**: Multi-task Cascaded Convolutional Networks for face detection
- **VGGFace2**: Pre-trained face recognition dataset

## 📧 Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check existing issues for solutions
- Include system info (macOS version, Python version, error messages)

---

**Made with ❤️ for privacy-conscious photo organization**
