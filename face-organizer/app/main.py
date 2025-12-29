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
from cluster import FaceClusterer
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
    if 'clusterer' not in st.session_state:
        st.session_state.clusterer = FaceClusterer()
    if 'clusters' not in st.session_state:
        st.session_state.clusters = None
    if 'scan_complete' not in st.session_state:
        st.session_state.scan_complete = False
    if 'embeddings_complete' not in st.session_state:
        st.session_state.embeddings_complete = False
    if 'clustering_complete' not in st.session_state:
        st.session_state.clustering_complete = False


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
                st.info("👉 Next: Go to 'Auto-Cluster People' to automatically group faces")

            except Exception as e:
                st.error(f"❌ Error generating embeddings: {e}")


# ============================================================================
# PAGE 4: AUTO-CLUSTER PEOPLE
# ============================================================================

def page_cluster():
    """Auto-cluster faces into people groups"""
    st.title("👥 Step 4: Auto-Cluster People")
    st.markdown("Automatically group similar faces (like Google Photos)")

    face_data = load_face_data()

    if not face_data:
        st.warning("⚠️ No faces detected yet. Please scan images first.")
        return

    # Check embeddings
    embeddings_exist = face_data[0].get('embedding') is not None if face_data else False
    if not embeddings_exist:
        st.warning("⚠️ Please generate embeddings first")
        return

    # Load existing clusters if available
    clusterer = st.session_state.clusterer
    if st.session_state.clusters is None:
        clusters = clusterer.load_clusters()
        if clusters:
            st.session_state.clusters = clusters
            st.session_state.clustering_complete = True

    st.divider()

    # Clustering parameters
    st.subheader("⚙️ Clustering Settings")

    col1, col2 = st.columns(2)

    with col1:
        eps = st.slider(
            "Similarity Threshold (eps)",
            min_value=0.3,
            max_value=0.8,
            value=0.5,
            step=0.05,
            help="Lower = stricter grouping (fewer false matches), Higher = looser grouping (may merge different people)"
        )

    with col2:
        min_samples = st.slider(
            "Minimum Faces per Person",
            min_value=2,
            max_value=10,
            value=3,
            help="Minimum faces needed to create a person cluster"
        )

    # Cluster button
    if st.button("🚀 Auto-Cluster Faces", type="primary"):
        with st.spinner("Clustering faces..."):
            try:
                clusters = clusterer.cluster_faces(face_data, eps=eps, min_samples=min_samples)

                if not clusters:
                    st.warning("No clusters found. Try adjusting parameters.")
                else:
                    st.session_state.clusters = clusters
                    st.session_state.clustering_complete = True
                    clusterer.save_clusters(clusters)

                    st.success(f"✓ Found {len(clusters)} people!")
                    st.rerun()

            except Exception as e:
                st.error(f"❌ Error during clustering: {e}")

    # Display clusters if available
    if st.session_state.clusters:
        st.divider()
        st.subheader("🎭 Discovered People")

        clusters = st.session_state.clusters

        # Get representatives
        representatives = clusterer.get_cluster_representatives(face_data, clusters)
        face_dict = {f['face_id']: f for f in face_data}

        # Show stats
        stats = clusterer.get_cluster_stats(clusters)
        col1, col2, col3 = st.columns(3)
        col1.metric("People Found", stats['num_clusters'])
        col2.metric("Total Faces Grouped", stats['total_faces'])
        col3.metric("Avg Faces/Person", f"{stats['average_size']:.1f}")

        st.divider()

        # Display clusters in grid
        st.markdown("**Click on a face to name the person or download their photos**")

        cols_per_row = 4
        cluster_ids = sorted(clusters.keys(), key=lambda x: len(clusters[x]), reverse=True)

        for idx, cluster_id in enumerate(cluster_ids):
            if idx % cols_per_row == 0:
                cols = st.columns(cols_per_row)

            with cols[idx % cols_per_row]:
                # Show representative face
                rep_face_id = representatives[cluster_id]
                rep_face = face_dict[rep_face_id]

                try:
                    face_img = Image.fromarray(rep_face['face_crop'])
                    st.image(face_img, use_container_width=True)
                except:
                    st.error("Image error")

                # Show cluster info
                num_faces = len(clusters[cluster_id])
                num_images = len(clusterer.get_images_for_cluster(cluster_id, clusters, face_data))

                # Check if named
                current_name = clusterer.get_cluster_name(cluster_id)

                if current_name:
                    st.success(f"**{current_name.title()}**")
                    st.caption(f"{num_faces} faces • {num_images} images")
                else:
                    st.info(f"**Person {cluster_id}**")
                    st.caption(f"{num_faces} faces • {num_images} images")

                # Name input
                with st.expander("✏️ Name / Download"):
                    if current_name:
                        st.write(f"Current: **{current_name.title()}**")

                    with st.form(key=f"name_form_{cluster_id}"):
                        name_input = st.text_input(
                            "Name this person",
                            value=current_name or "",
                            key=f"name_input_{cluster_id}",
                            placeholder="e.g., mom"
                        )
                        submit = st.form_submit_button("Save Name")

                        if submit and name_input:
                            clusterer.assign_cluster_name(cluster_id, name_input)
                            clusterer.save_clusters(clusters)
                            st.success(f"✓ Named: {name_input.title()}")
                            st.rerun()

                    # Download button
                    if st.button("📥 Download Photos", key=f"download_{cluster_id}"):
                        st.session_state[f'download_cluster_{cluster_id}'] = True
                        st.rerun()

        st.divider()
        st.info("👉 **Next Steps:** Name your people above, then go to 'Organize & Download' to create folders")

        # Optional manual labeling prompt
        with st.expander("🔧 Advanced: Manual Refinement"):
            st.markdown("""
            **Want more control?**

            - Go to **'Manual Labeling'** to label additional faces
            - Go to **'KNN Classification'** to use supervised learning
            - This is optional - clustering often works great on its own!
            """)


# ============================================================================
# PAGE 5: MANUAL LABELING (OPTIONAL)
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
    st.title("📂 Step 6: Organize & Download")
    st.markdown("Create folders and download organized photos")

    face_data = load_face_data()
    label_manager = st.session_state.label_manager
    clusterer = st.session_state.clusterer

    if not face_data:
        st.warning("⚠️ No faces detected yet. Please scan images first.")
        return

    # Determine source: clusters or manual labels
    use_clusters = False
    all_labels = {}

    # Priority 1: Check for named clusters
    if st.session_state.clusters:
        clusters = st.session_state.clusters
        for cluster_id, face_ids in clusters.items():
            cluster_name = clusterer.get_cluster_name(cluster_id)
            if cluster_name:
                for face_id in face_ids:
                    all_labels[face_id] = cluster_name

        if len(all_labels) > 0:
            use_clusters = True
            st.info(f"ℹ️ Using cluster-based organization ({len(all_labels)} labeled faces from {len(clusterer.cluster_names)} named clusters)")

    # Priority 2: Manual labels as fallback or supplement
    manual_labels = label_manager.get_all_labels()
    if not use_clusters and len(manual_labels) > 0:
        all_labels = manual_labels
        st.info(f"ℹ️ Using manual labels ({len(all_labels)} labeled faces)")
    elif not use_clusters and len(manual_labels) == 0:
        # No labels at all
        pass

    # Merge both if available
    if use_clusters and len(manual_labels) > 0:
        for face_id, label in manual_labels.items():
            if face_id not in all_labels:
                all_labels[face_id] = label

    unique_people = sorted(list(set(all_labels.values()))) if all_labels else []

    # Statistics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Faces", len(face_data))
    col2.metric("Labeled Faces", len(all_labels))
    col3.metric("Unique People", len(unique_people))

    if not unique_people:
        st.warning("⚠️ No people found. Please either:\n- Auto-cluster faces and name them, OR\n- Manually label faces")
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

    # Count faces per person
    person_counts = {}
    for label in all_labels.values():
        person_counts[label] = person_counts.get(label, 0) + 1

    cols = st.columns(min(4, len(unique_people)))
    for idx, person in enumerate(sorted(unique_people)):
        with cols[idx % len(cols)]:
            count = person_counts.get(person, 0)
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
                "2. Generate Embeddings",
                "3. Auto-Cluster People",
                "4. Manual Labeling (Optional)",
                "5. KNN Classification (Optional)",
                "6. Organize & Download"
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
    elif "Embeddings" in page:
        page_embeddings()
    elif "Auto-Cluster" in page:
        page_cluster()
    elif "Manual Labeling" in page:
        page_label()
    elif "KNN Classification" in page:
        page_classify()
    elif "Organize" in page:
        page_organize()


if __name__ == "__main__":
    main()
