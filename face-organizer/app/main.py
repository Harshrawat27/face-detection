"""
Face Organizer - Main Streamlit Application
Local-first photo organization using face recognition
"""

import streamlit as st
import os
from pathlib import Path
from PIL import Image
import joblib
import json
from typing import Dict, List

# Import custom modules
from scan import ImageScanner
from embeddings import FaceEmbedder
from labeling import LabelManager
from classify import FaceClassifier
from organize import PhotoOrganizer


# Page configuration
st.set_page_config(
    page_title="Face Organizer",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize session state
def init_session_state():
    """Initialize Streamlit session state variables"""
    if 'face_data' not in st.session_state:
        st.session_state.face_data = None
    if 'embedder' not in st.session_state:
        st.session_state.embedder = None
    if 'label_manager' not in st.session_state:
        st.session_state.label_manager = LabelManager()
    if 'scan_complete' not in st.session_state:
        st.session_state.scan_complete = False
    if 'embeddings_complete' not in st.session_state:
        st.session_state.embeddings_complete = False


def load_face_data() -> List[Dict]:
    """Load face data from pickle file"""
    faces_path = "data/faces.pkl"
    if os.path.exists(faces_path):
        return joblib.load(faces_path)
    return []


def save_face_data(face_data: List[Dict]):
    """Save face data to pickle file"""
    os.makedirs("data", exist_ok=True)
    joblib.dump(face_data, "data/faces.pkl")


# ============================================================================
# PAGE 1: IMAGE SCANNING
# ============================================================================

def page_scan():
    """Image scanning and face detection page"""
    st.title("📁 Step 1: Scan Images")
    st.markdown("Detect faces in your photo collection")

    # Directory input
    st.subheader("Select Image Directory")

    col1, col2 = st.columns([3, 1])

    with col1:
        image_dir = st.text_input(
            "Path to your photos",
            value="",
            placeholder="/path/to/your/photos",
            help="Enter the full path to your photo directory"
        )

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        scan_button = st.button("🔍 Start Scan", type="primary", use_container_width=True)

    # Show existing scan info
    face_data = load_face_data()
    if face_data:
        st.success(f"✓ Previous scan found: {len(face_data)} faces detected")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Faces", len(face_data))

        unique_images = len(set(f['image_path'] for f in face_data))
        col2.metric("Total Images", unique_images)

        labeled_count = len(st.session_state.label_manager.get_all_labels())
        col3.metric("Labeled Faces", labeled_count)

    # Scan button action
    if scan_button:
        if not image_dir or not os.path.exists(image_dir):
            st.error("❌ Please enter a valid directory path")
        else:
            with st.spinner("🔍 Scanning images and detecting faces..."):
                try:
                    # Initialize scanner
                    scanner = ImageScanner()

                    # Scan directory
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    status_text.text("Finding images...")
                    progress_bar.progress(25)

                    result = scanner.scan_directory(image_dir)
                    progress_bar.progress(100)

                    st.session_state.face_data = result['faces']
                    st.session_state.scan_complete = True

                    # Show results
                    st.success("✓ Scan complete!")

                    col1, col2 = st.columns(2)
                    col1.metric("Images Processed", result['total_images'])
                    col2.metric("Faces Detected", result['total_faces'])

                    st.info("👉 Next: Go to 'Label Faces' to start labeling")

                except Exception as e:
                    st.error(f"❌ Error during scan: {e}")


# ============================================================================
# PAGE 2: FACE LABELING
# ============================================================================

def page_label():
    """Face labeling interface"""
    st.title("🏷️ Step 2: Label Faces")
    st.markdown("Manually label example faces to train the AI")

    # Load face data
    face_data = load_face_data()

    if not face_data:
        st.warning("⚠️ No faces detected yet. Please scan images first.")
        return

    # Statistics
    label_manager = st.session_state.label_manager
    all_labels = label_manager.get_all_labels()
    unique_people = label_manager.get_unique_labels()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Faces", len(face_data))
    col2.metric("Labeled Faces", len(all_labels))
    col3.metric("Unique People", len(unique_people))

    # Show label counts
    if unique_people:
        st.subheader("Current Labels")
        label_counts = label_manager.get_label_counts()

        cols = st.columns(min(4, len(label_counts)))
        for idx, (person, count) in enumerate(sorted(label_counts.items())):
            with cols[idx % len(cols)]:
                st.metric(person.title(), count)

    st.divider()

    # Labeling interface
    st.subheader("Label Faces")

    # Filter options
    filter_option = st.radio(
        "Show:",
        ["Unlabeled Only", "All Faces", "Labeled Only"],
        horizontal=True
    )

    # Filter faces based on selection
    if filter_option == "Unlabeled Only":
        faces_to_show = [f for f in face_data if f['face_id'] not in all_labels]
    elif filter_option == "Labeled Only":
        faces_to_show = [f for f in face_data if f['face_id'] in all_labels]
    else:
        faces_to_show = face_data

    if not faces_to_show:
        st.info("No faces to show with current filter")
        return

    # Pagination
    faces_per_page = 12
    total_pages = (len(faces_to_show) - 1) // faces_per_page + 1

    page_num = st.number_input(
        "Page",
        min_value=1,
        max_value=total_pages,
        value=1,
        help=f"Total pages: {total_pages}"
    )

    start_idx = (page_num - 1) * faces_per_page
    end_idx = min(start_idx + faces_per_page, len(faces_to_show))
    page_faces = faces_to_show[start_idx:end_idx]

    # Display faces in grid
    cols = st.columns(4)

    for idx, face in enumerate(page_faces):
        with cols[idx % 4]:
            face_id = face['face_id']

            # Display face image
            try:
                face_img = Image.fromarray(face['face_crop'])
                st.image(face_img, use_container_width=True)
            except:
                st.error("Image error")

            # Show current label or input
            current_label = label_manager.get_label(face_id)

            if current_label:
                st.success(f"✓ {current_label.title()}")
                if st.button("Remove", key=f"remove_{face_id}"):
                    label_manager.remove_label(face_id)
                    st.rerun()
            else:
                # Label input
                with st.form(key=f"form_{face_id}"):
                    label_input = st.text_input(
                        "Name",
                        key=f"input_{face_id}",
                        placeholder="e.g., london uncle"
                    )
                    submit = st.form_submit_button("Save", use_container_width=True)

                    if submit and label_input:
                        label_manager.add_label(face_id, label_input)
                        st.rerun()

    st.caption(f"Showing faces {start_idx + 1}-{end_idx} of {len(faces_to_show)}")


# ============================================================================
# PAGE 3: GENERATE EMBEDDINGS
# ============================================================================

def page_embeddings():
    """Generate face embeddings"""
    st.title("🧮 Step 3: Generate Embeddings")
    st.markdown("Convert faces to mathematical representations")

    face_data = load_face_data()

    if not face_data:
        st.warning("⚠️ No faces detected yet. Please scan images first.")
        return

    # Check if embeddings exist
    embeddings_exist = face_data[0].get('embedding') is not None if face_data else False

    col1, col2 = st.columns(2)
    col1.metric("Total Faces", len(face_data))

    if embeddings_exist:
        col2.metric("Embeddings", "✓ Generated")
        st.success("✓ Embeddings already generated")
    else:
        col2.metric("Embeddings", "Not generated")

    st.divider()

    # Generate button
    if st.button("🚀 Generate Embeddings", type="primary", disabled=embeddings_exist):
        with st.spinner("Generating embeddings..."):
            try:
                # Initialize embedder
                if st.session_state.embedder is None:
                    st.session_state.embedder = FaceEmbedder()

                embedder = st.session_state.embedder

                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()

                # Generate embeddings
                for idx, face in enumerate(face_data):
                    status_text.text(f"Processing face {idx + 1}/{len(face_data)}")

                    face_img = Image.fromarray(face['face_crop'])
                    face_tensor = embedder.preprocess_face(face_img)
                    embedding = embedder.get_embedding(face_tensor)

                    face['embedding'] = embedding

                    progress_bar.progress((idx + 1) / len(face_data))

                # Save updated face data
                save_face_data(face_data)
                st.session_state.embeddings_complete = True

                st.success("✓ Embeddings generated successfully!")
                st.info("👉 Next: Go to 'Auto-Assign' to classify faces")

            except Exception as e:
                st.error(f"❌ Error generating embeddings: {e}")


# ============================================================================
# PAGE 4: AUTO-ASSIGN LABELS
# ============================================================================

def page_classify():
    """Auto-assign labels using KNN"""
    st.title("🤖 Step 4: Auto-Assign Labels")
    st.markdown("Use AI to automatically label remaining faces")

    face_data = load_face_data()
    label_manager = st.session_state.label_manager

    if not face_data:
        st.warning("⚠️ No faces detected yet. Please scan images first.")
        return

    # Check embeddings
    embeddings_exist = face_data[0].get('embedding') is not None if face_data else False
    if not embeddings_exist:
        st.warning("⚠️ Please generate embeddings first")
        return

    # Statistics
    all_labels = label_manager.get_all_labels()
    unlabeled_count = len(face_data) - len(all_labels)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Faces", len(face_data))
    col2.metric("Labeled", len(all_labels))
    col3.metric("Unlabeled", unlabeled_count)

    if len(all_labels) == 0:
        st.warning("⚠️ Please label at least a few faces first in the 'Label Faces' page")
        return

    st.divider()

    # Classifier settings
    st.subheader("Classifier Settings")

    col1, col2 = st.columns(2)

    with col1:
        n_neighbors = st.slider(
            "Number of Neighbors (K)",
            min_value=1,
            max_value=10,
            value=5,
            help="Higher K = more conservative classification"
        )

    with col2:
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.05,
            help="Minimum confidence to assign a label"
        )

    # Classify button
    if st.button("🚀 Start Classification", type="primary"):
        with st.spinner("Classifying faces..."):
            try:
                classifier = FaceClassifier(
                    n_neighbors=n_neighbors,
                    confidence_threshold=confidence_threshold
                )

                # Get current labels
                labels = label_manager.get_all_labels()

                # Classify faces
                predictions = classifier.classify_faces(face_data, labels)

                if not predictions:
                    st.warning("No new labels assigned. Try lowering the confidence threshold.")
                else:
                    # Update labels
                    for face_id, (predicted_label, confidence) in predictions.items():
                        label_manager.add_label(face_id, predicted_label)

                    st.success(f"✓ Assigned labels to {len(predictions)} faces!")

                    # Show distribution
                    st.subheader("New Labels Assigned")
                    label_counts = {}
                    for label, conf in predictions.values():
                        label_counts[label] = label_counts.get(label, 0) + 1

                    for person, count in sorted(label_counts.items()):
                        st.write(f"**{person.title()}**: {count} faces")

                    st.info("👉 Next: Go to 'Organize Photos' to create folders")

            except Exception as e:
                st.error(f"❌ Error during classification: {e}")


# ============================================================================
# PAGE 5: ORGANIZE PHOTOS
# ============================================================================

def page_organize():
    """Organize photos into folders"""
    st.title("📂 Step 5: Organize Photos")
    st.markdown("Create folders and copy images")

    face_data = load_face_data()
    label_manager = st.session_state.label_manager

    if not face_data:
        st.warning("⚠️ No faces detected yet. Please scan images first.")
        return

    # Statistics
    all_labels = label_manager.get_all_labels()
    unique_people = label_manager.get_unique_labels()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Faces", len(face_data))
    col2.metric("Labeled Faces", len(all_labels))
    col3.metric("Unique People", len(unique_people))

    if not unique_people:
        st.warning("⚠️ No labels found. Please label faces first.")
        return

    st.divider()

    # Organization settings
    st.subheader("Organization Settings")

    output_dir = st.text_input(
        "Output Directory",
        value="output",
        help="Directory where organized folders will be created"
    )

    copy_mode = st.radio(
        "File Operation",
        ["Copy files (recommended)", "Move files"],
        help="Copy keeps originals, Move removes them"
    )

    # Show what will be created
    st.subheader("Folders to Create")
    st.write("The following person folders will be created:")

    cols = st.columns(min(4, len(unique_people)))
    for idx, person in enumerate(sorted(unique_people)):
        with cols[idx % len(cols)]:
            count = label_manager.get_label_counts()[person]
            st.info(f"**{person.title()}**\n{count} faces")

    st.divider()

    # Organize button
    if st.button("🚀 Organize Photos", type="primary"):
        with st.spinner("Organizing photos..."):
            try:
                organizer = PhotoOrganizer(output_dir=output_dir)

                labels = label_manager.get_all_labels()
                copy = (copy_mode == "Copy files (recommended)")

                # Organize
                stats = organizer.organize_photos(face_data, labels, copy_mode=copy)

                # Generate report
                report_text = organizer.generate_report(stats)

                st.success("✓ Photos organized successfully!")

                # Show results
                st.subheader("📊 Results")

                for person, data in sorted(stats.items()):
                    with st.expander(f"{person.title()} ({data['count']} images)"):
                        st.write(f"**Folder:** `{output_dir}/{person}/`")
                        st.write(f"**Images:** {data['count']}")

                st.balloons()

            except Exception as e:
                st.error(f"❌ Error organizing photos: {e}")


# ============================================================================
# SIDEBAR & NAVIGATION
# ============================================================================

def sidebar():
    """Render sidebar with navigation and info"""
    with st.sidebar:
        st.title("📸 Face Organizer")
        st.caption("Local-first photo organization")

        st.divider()

        # Navigation
        page = st.radio(
            "Navigation",
            [
                "1. Scan Images",
                "2. Label Faces",
                "3. Generate Embeddings",
                "4. Auto-Assign",
                "5. Organize Photos"
            ],
            label_visibility="collapsed"
        )

        st.divider()

        # Quick stats
        st.subheader("Quick Stats")

        face_data = load_face_data()
        if face_data:
            st.metric("Total Faces", len(face_data))

            label_manager = st.session_state.label_manager
            labeled = len(label_manager.get_all_labels())
            st.metric("Labeled", labeled)

            people = len(label_manager.get_unique_labels())
            st.metric("People", people)
        else:
            st.info("No data yet")

        st.divider()

        # Info
        with st.expander("ℹ️ About"):
            st.markdown("""
            **Face Organizer** automatically organizes photos by detecting and recognizing faces.

            - 100% local processing
            - Privacy-focused
            - Open source
            - Apple Silicon optimized
            """)

        return page


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    """Main application entry point"""
    init_session_state()

    # Sidebar navigation
    page = sidebar()

    # Route to appropriate page
    if "Scan" in page:
        page_scan()
    elif "Label" in page:
        page_label()
    elif "Embeddings" in page:
        page_embeddings()
    elif "Auto-Assign" in page:
        page_classify()
    elif "Organize" in page:
        page_organize()


if __name__ == "__main__":
    main()
