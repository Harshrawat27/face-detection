# 🎭 Auto-Clustering Guide

## New Feature: Google Photos-Style Face Clustering

Your Face Organizer now has **automatic face clustering** - just like Google Photos! This means you can organize photos **without manually labeling hundreds of faces**.

## How It Works

### Old Workflow (Semi-Supervised):
1. Scan images
2. **Label 100+ faces manually** ← Tedious!
3. KNN classifies remaining faces
4. Organize photos

### New Workflow (Unsupervised):
1. Scan images
2. Generate embeddings
3. **Auto-cluster automatically groups people** ← Fast!
4. Name the clusters (optional)
5. Organize & download

## Step-by-Step Usage

### 1. Scan & Generate Embeddings (Same as Before)

**Page 1: Scan Images**
- Enter your photo directory
- Click "Start Scan"

**Page 2: Generate Embeddings**
- Click "Generate Embeddings"
- Wait 5-10 minutes

### 2. Auto-Cluster People (NEW!)

**Page 3: Auto-Cluster People**

This page automatically groups similar faces together.

**Settings:**
- **Similarity Threshold (eps)**:
  - `0.3-0.4`: Very strict (fewer false matches, might split one person)
  - `0.5` (default): Balanced
  - `0.6-0.7`: Looser (might merge similar-looking people)

- **Minimum Faces per Person**:
  - `2`: Include people with just 2 photos
  - `3` (default): Reasonable minimum
  - `5+`: Only people with many photos

**What You'll See:**
- Grid of discovered people
- Representative face for each person
- Number of faces and images per person

**Actions:**
- **Name people**: Click "Name / Download" → Type their name
- **Download photos**: Click "Download Photos" for instant zip download

### 3. Organize & Download

**Page 6: Organize & Download**

- Choose output directory
- Click "Organize Photos"
- Get folders: `output/mom/`, `output/dad/`, etc.

## Clustering Parameters Guide

### Similarity Threshold (eps)

**How to choose:**

| eps | Use When | Result |
|-----|----------|---------|
| 0.35 | People look very different | Strict grouping, may split twins |
| 0.45 | Normal family photos | Good balance |
| 0.50 | Default - try this first | Usually works well |
| 0.60 | People look similar | May merge lookalikes |
| 0.70 | Low quality/blurry photos | Very loose grouping |

**Tip**: Start with 0.5. If you see one person split into multiple clusters, increase it. If different people are merged, decrease it.

### Minimum Samples

**How to choose:**

| Min | Use When | Result |
|-----|----------|---------|
| 2 | Want everyone, even rare people | Includes people with just 2 photos |
| 3 | Balanced (default) | Good for most cases |
| 5 | Only main people | Filters out rare appearances |
| 10+ | Core family/friends only | Very selective |

## Comparison: Clustering vs Manual Labeling

### Auto-Clustering ✅
- ✅ **Fast**: No manual labeling needed
- ✅ **Discovers everyone**: Finds people you might forget
- ✅ **Easy to use**: Just click and name
- ❌ May need parameter tuning
- ❌ ~85-95% accurate (not perfect)

### Manual Labeling + KNN ✅
- ✅ **More accurate**: You control labels
- ✅ **Works for specific people**: Focus on who you care about
- ❌ **Tedious**: Must label many faces
- ❌ **Time-consuming**: 30-60 minutes for large collections
- ❌ Might miss people you don't label

## Best Workflow: Hybrid Approach

**Recommended for best results:**

1. **Start with auto-clustering** (Page 3)
   - Quick overview of everyone in photos
   - Name the obvious people

2. **Check results** (Page 6)
   - Organize and review folders
   - Note any mistakes

3. **Optional refinement** (Pages 4-5)
   - If accuracy isn't good enough:
   - Go to "Manual Labeling" for problem faces
   - Use "KNN Classification" to refine

## Troubleshooting

### "Too many people detected"
- Increase **Minimum Faces** to 5-10
- Increase **eps** to 0.6 (merges similar faces)

### "One person split into multiple clusters"
- Increase **eps** to 0.6-0.7
- Or manually merge: name both clusters the same

### "Different people in same cluster"
- Decrease **eps** to 0.4-0.45
- Check if they actually look similar!

### "Some people not detected"
- Decrease **Minimum Faces** to 2
- Check if their faces are clear (not blurry/side-angle)

## Download Individual People

**New Feature**: You can now download photos for one person at a time!

1. Go to **Page 3: Auto-Cluster People**
2. Find the person's cluster
3. Click "Download Photos"
4. Get a ZIP file with all their photos

Perfect for:
- Sharing photos with specific family members
- Creating person-specific albums
- Quick access without full organization

## Tips for Best Results

### Photo Quality
- ✅ Clear, front-facing faces work best
- ✅ Good lighting helps
- ❌ Very blurry faces may cluster incorrectly
- ❌ Sunglasses/masks reduce accuracy

### Cluster Naming
- Name everyone you recognize
- Use consistent names: "mom" not "Mom" or "mother"
- Unnamed clusters won't be organized

### Re-clustering
- You can re-cluster anytime with different parameters
- Previous names are saved
- Experiment to find best settings!

## Advanced: Merge Clusters Manually

If you see the same person split into 2+ clusters:

**Option 1: Name them the same**
- Cluster 5 → "dad"
- Cluster 12 → "dad"
- When organizing, both will go to `output/dad/`

**Option 2: Use Manual Labeling**
- Go to "Manual Labeling" page
- Label faces from both clusters as "dad"
- Re-run "KNN Classification"

## Questions?

**Q: Can I use both clustering AND manual labeling?**
A: Yes! The system automatically combines both.

**Q: Which is better for my 2700 photos?**
A: Start with clustering - saves hours of labeling!

**Q: Can I change cluster names later?**
A: Yes, names are saved. You can rename anytime.

**Q: What if clustering is inaccurate?**
A: Try different parameters, or use manual labeling for problem faces.

---

**Enjoy your automatic photo organization!** 📸✨
