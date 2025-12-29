"""
Example: Programmatic Usage of Face Organizer
This script demonstrates how to use Face Organizer without the Streamlit UI
"""

import os
from app.scan import ImageScanner
from app.embeddings import FaceEmbedder
from app.labeling import LabelManager
from app.classify import FaceClassifier
from app.organize import PhotoOrganizer


def main():
    """Example workflow using Face Organizer programmatically"""

    # Configuration
    IMAGE_DIR = "/path/to/your/photos"  # Change this!
    OUTPUT_DIR = "output"

    print("=" * 60)
    print("Face Organizer - Programmatic Example")
    print("=" * 60)
    print()

    # Step 1: Scan images and detect faces
    print("Step 1: Scanning images...")
    scanner = ImageScanner()
    result = scanner.scan_directory(IMAGE_DIR, save_path="data/faces.pkl")
    face_data = result['faces']
    print(f"✓ Found {len(face_data)} faces in {result['total_images']} images")
    print()

    # Step 2: Generate embeddings
    print("Step 2: Generating embeddings...")
    embedder = FaceEmbedder()

    for idx, face in enumerate(face_data):
        if idx % 100 == 0:
            print(f"   Processing face {idx}/{len(face_data)}")

        # Convert face crop to PIL Image
        from PIL import Image
        import numpy as np
        face_img = Image.fromarray(face['face_crop'])

        # Generate embedding
        face_tensor = embedder.preprocess_face(face_img)
        embedding = embedder.get_embedding(face_tensor)
        face['embedding'] = embedding

    print(f"✓ Generated embeddings for {len(face_data)} faces")
    print()

    # Step 3: Manual labeling (you need to implement this part)
    print("Step 3: Loading labels...")
    label_manager = LabelManager()

    # Example: Add some labels manually
    # In a real scenario, you'd label faces through the UI or another method
    # label_manager.add_label(face_id=0, label="mom")
    # label_manager.add_label(face_id=5, label="dad")
    # label_manager.add_label(face_id=10, label="london uncle")

    all_labels = label_manager.get_all_labels()
    print(f"✓ Loaded {len(all_labels)} manual labels")
    print()

    if len(all_labels) == 0:
        print("⚠️  No labels found. Please label faces first using the Streamlit UI")
        print("   or by calling label_manager.add_label(face_id, label)")
        return

    # Step 4: Classify remaining faces
    print("Step 4: Classifying faces with KNN...")
    classifier = FaceClassifier(n_neighbors=5, confidence_threshold=0.6)

    predictions = classifier.classify_faces(face_data, all_labels)

    print(f"✓ Classified {len(predictions)} faces")

    # Update labels with predictions
    for face_id, (label, confidence) in predictions.items():
        label_manager.add_label(face_id, label)
        print(f"   Face {face_id}: {label} (confidence: {confidence:.2f})")

    print()

    # Step 5: Organize photos
    print("Step 5: Organizing photos...")
    organizer = PhotoOrganizer(output_dir=OUTPUT_DIR)

    all_labels = label_manager.get_all_labels()
    stats = organizer.organize_photos(face_data, all_labels, copy_mode=True)

    print()
    print("=" * 60)
    print("Organization Complete!")
    print("=" * 60)
    print()

    for person, data in sorted(stats.items()):
        print(f"{person.title()}: {data['count']} images")

    print()
    print(f"Check your organized photos in: {OUTPUT_DIR}/")


if __name__ == "__main__":
    # Safety check
    if not os.path.exists("/path/to/your/photos"):
        print("⚠️  Please edit this script and set IMAGE_DIR to your photo directory")
        print("   Current path: /path/to/your/photos")
        print()
        print("Example:")
        print('   IMAGE_DIR = "/Users/yourname/Pictures/Family"')
    else:
        main()
