# 🏗️ Architecture Documentation

## System Overview

Face Organizer is a local-first face recognition system designed for privacy-conscious photo organization. The system uses deep learning models for face detection and recognition, combined with semi-supervised learning for efficient labeling.

## Data Flow

```
┌─────────────────┐
│  Image Files    │
│  (~2700 photos) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   MTCNN         │  Step 1: Face Detection
│   Detector      │  - Detects all faces
│                 │  - Extracts bounding boxes
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ FaceNet         │  Step 2: Embedding Generation
│ InceptionResV1  │  - Converts faces to 512-D vectors
│ (VGGFace2)      │  - Uses MPS acceleration
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Human Labels    │  Step 3: Manual Labeling
│ (3-10 per       │  - User labels example faces
│  person)        │  - Stored in labels.json
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ KNN Classifier  │  Step 4: Auto-Classification
│ (scikit-learn)  │  - Trains on labeled examples
│                 │  - Predicts remaining faces
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Photo Organizer │  Step 5: Folder Organization
│                 │  - Creates person folders
│                 │  - Copies images (multi-person support)
└─────────────────┘
```

## Component Architecture

### 1. Image Scanner (`scan.py`)

**Purpose**: Detect faces in photos and extract metadata

**Key Components**:
- `ImageScanner` class
  - Recursively scans directories
  - Uses MTCNN for face detection
  - Supports multiple faces per image
  - Handles various image formats (JPEG, PNG, BMP, TIFF, WebP)

**Output**:
- Pickle file (`data/faces.pkl`) containing:
  - Face ID
  - Image path
  - Bounding box coordinates
  - Face crop (numpy array)
  - Metadata

**Performance**:
- ~30-90 minutes for 2700 images
- Parallelizable (but runs sequentially for simplicity)

### 2. Embedding Generator (`embeddings.py`)

**Purpose**: Convert face images to mathematical representations

**Key Components**:
- `FaceEmbedder` class
  - Loads pre-trained FaceNet model
  - Auto-detects MPS/CPU
  - Generates 512-dimensional embeddings

**Model Details**:
- Architecture: InceptionResnetV1
- Pre-training: VGGFace2 dataset
- Input: 160x160 RGB images
- Output: 512-D normalized vectors

**Optimization**:
- Uses Apple MPS when available
- Batch processing support
- Memory-efficient processing

### 3. Label Manager (`labeling.py`)

**Purpose**: Store and manage face labels

**Key Components**:
- `LabelManager` class
  - JSON-based persistence
  - CRUD operations for labels
  - Label statistics and queries

**Data Structure**:
```json
{
  "0": "mom",
  "5": "dad",
  "12": "london uncle",
  "18": "india uncle"
}
```

**Features**:
- Automatic label normalization (lowercase, trimmed)
- Import/export functionality
- Label counting and statistics

### 4. Face Classifier (`classify.py`)

**Purpose**: Semi-supervised learning for face recognition

**Key Components**:
- `FaceClassifier` class
  - K-Nearest Neighbors algorithm
  - Distance-weighted voting
  - Confidence-based filtering

**Algorithm**:
1. Train KNN on labeled face embeddings
2. For each unlabeled face:
   - Find K nearest neighbors in embedding space
   - Compute weighted average of neighbor labels
   - Assign label if confidence > threshold

**Parameters**:
- `n_neighbors` (default: 5)
  - Higher K = more conservative
  - Lower K = more sensitive to local patterns
- `confidence_threshold` (default: 0.6)
  - Higher = fewer assignments, higher accuracy
  - Lower = more assignments, lower accuracy

**Distance Metric**: Euclidean distance in 512-D space

### 5. Photo Organizer (`organize.py`)

**Purpose**: Create person folders and organize photos

**Key Components**:
- `PhotoOrganizer` class
  - Folder creation
  - Image copying/moving
  - Multi-person photo handling
  - Duplicate filename management

**Workflow**:
1. Group faces by image path
2. Create folders for each unique person
3. For each image:
   - If multiple people detected → copy to multiple folders
   - Handle filename conflicts with counters
4. Generate organization report

**Features**:
- Copy mode (preserves originals)
- Move mode (removes originals)
- Automatic duplicate resolution
- Statistics and reporting

## UI Architecture (Streamlit)

### Page Structure

```
main.py
├── Page 1: Image Scan
│   ├── Directory input
│   ├── Scan button
│   └── Progress visualization
│
├── Page 2: Face Labeling
│   ├── Face grid display
│   ├── Filter options (labeled/unlabeled/all)
│   ├── Pagination
│   └── Label input forms
│
├── Page 3: Generate Embeddings
│   ├── Embedding status
│   ├── Generate button
│   └── Progress bar
│
├── Page 4: Auto-Assign
│   ├── Statistics display
│   ├── Classifier settings (K, threshold)
│   ├── Classify button
│   └── Results visualization
│
└── Page 5: Organize Photos
    ├── Output directory selection
    ├── Copy/move option
    ├── Folder preview
    └── Organization report
```

### Session State Management

Streamlit maintains state across page reloads:
- `face_data`: Loaded face information
- `embedder`: Cached FaceEmbedder instance
- `label_manager`: Persistent label storage
- `scan_complete`: Workflow tracking flags

## Data Persistence

### File Structure

```
data/
├── faces.pkl          # Joblib-serialized face data
│                      # Contains: crops, bboxes, embeddings
│
└── labels.json        # Human-assigned labels
                       # Format: {face_id: label}
```

### faces.pkl Schema

```python
[
    {
        'face_id': 0,
        'image_path': '/path/to/photo.jpg',
        'bbox': [x1, y1, x2, y2],
        'face_crop': np.ndarray,  # RGB image
        'embedding': np.ndarray,  # 512-D vector
        'label': 'mom'  # or None if unlabeled
    },
    # ... more faces
]
```

## Performance Considerations

### Memory Usage

**Per-image overhead**:
- Face crop: ~40KB (160x160x3 uint8)
- Embedding: ~2KB (512 float32)
- Metadata: ~1KB

**Total for 2700 images with ~4000 faces**:
- Face crops: ~160MB
- Embeddings: ~8MB
- Total: ~200MB in memory

### Processing Time (M2 Pro, 16GB RAM)

| Operation | Time | Parallelizable |
|-----------|------|----------------|
| Face Detection | 30-90 min | Yes |
| Embedding Generation | 5-10 min | Yes |
| KNN Training | <1 sec | No |
| KNN Prediction | <1 sec | Yes |
| Photo Organization | 2-5 min | Yes |

### Optimization Opportunities

1. **Batch Processing**: Currently sequential, can be parallelized
2. **GPU Utilization**: Better MPS batch handling
3. **Caching**: Cache embeddings to avoid recomputation
4. **Incremental Processing**: Process only new images
5. **Thumbnail Generation**: Store lower-res crops to save memory

## Security & Privacy

### Privacy Guarantees

1. **No Network Communication**:
   - All processing happens locally
   - No data sent to external servers
   - No telemetry or analytics

2. **Data Storage**:
   - All data stored on local filesystem
   - No cloud sync
   - User controls all data

3. **Model Loading**:
   - Pre-trained models downloaded once during installation
   - No dynamic model updates
   - Models run entirely on-device

### Security Considerations

1. **Input Validation**:
   - Image format checking
   - Path traversal prevention
   - File size limits

2. **Data Sanitization**:
   - Label normalization
   - Filename sanitization
   - Path validation

## Future Enhancements

### Short-term
- [ ] Batch processing optimization
- [ ] Progress persistence (resume interrupted scans)
- [ ] Face quality filtering
- [ ] Advanced filtering in UI

### Medium-term
- [ ] Video support (extract frames)
- [ ] Duplicate photo detection
- [ ] Face clustering (unsupervised)
- [ ] Export organized structure as JSON

### Long-term
- [ ] Multi-GPU support
- [ ] Real-time camera integration
- [ ] Face aging tracking
- [ ] Family relationship mapping

## Technology Stack

### Core Dependencies

| Library | Purpose | Version |
|---------|---------|---------|
| PyTorch | Deep learning framework | 2.1.2 |
| facenet-pytorch | Face detection & recognition | 2.6.0 |
| Streamlit | Web UI framework | 1.29.0 |
| scikit-learn | KNN classifier | 1.3.2 |
| Pillow | Image processing | 10.1.0 |
| NumPy | Numerical computing | 1.24.3 |
| joblib | Data serialization | 1.3.2 |

### Model Details

**MTCNN** (Multi-task Cascaded Convolutional Networks):
- 3-stage cascade: P-Net → R-Net → O-Net
- Detects faces and facial landmarks
- Robust to scale and rotation

**FaceNet** (InceptionResnetV1):
- Pre-trained on VGGFace2 (3.3M images, 9131 identities)
- Triplet loss training
- 512-D embedding space
- >99% accuracy on LFW benchmark

## References

- [FaceNet Paper](https://arxiv.org/abs/1503.03832)
- [MTCNN Paper](https://arxiv.org/abs/1604.02878)
- [facenet-pytorch](https://github.com/timesler/facenet-pytorch)
- [VGGFace2 Dataset](http://www.robots.ox.ac.uk/~vgg/data/vgg_face2/)
