"""
Image scanning and face detection using MTCNN
Handles recursive directory traversal and face extraction
"""

import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from PIL import Image
import torch
from facenet_pytorch import MTCNN
import numpy as np
from tqdm import tqdm
import joblib


class ImageScanner:
    """Scan directories and detect faces in images"""

    # Supported image formats
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, device: Optional[str] = None):
        """
        Initialize MTCNN face detector

        Args:
            device: Device to use ('mps', 'cpu', or None for auto-detect)
        """
        # Force CPU for MTCNN due to MPS adaptive pooling bug
        # MPS has issues with MTCNN's adaptive pooling operations
        # This is a known PyTorch limitation on Apple Silicon
        if device is None:
            self.device = torch.device("cpu")
            if torch.backends.mps.is_available():
                print("⚠️  Note: Using CPU for face detection (MPS has compatibility issues with MTCNN)")
        else:
            self.device = torch.device(device)

        # Initialize MTCNN with optimized settings
        self.mtcnn = MTCNN(
            image_size=160,
            margin=20,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            device=self.device,
            keep_all=True  # Detect multiple faces per image
        )
        print(f"✓ MTCNN initialized on {self.device}")

    def find_images(self, directory: str) -> List[str]:
        """
        Recursively find all supported images in directory

        Args:
            directory: Root directory to scan

        Returns:
            List of absolute image paths
        """
        image_paths = []
        directory = Path(directory)

        if not directory.exists():
            raise ValueError(f"Directory does not exist: {directory}")

        for file_path in directory.rglob('*'):
            if file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                image_paths.append(str(file_path.absolute()))

        return sorted(image_paths)

    def detect_faces(self, image_path: str) -> Tuple[List[np.ndarray], List[List[int]]]:
        """
        Detect all faces in an image

        Args:
            image_path: Path to image file

        Returns:
            Tuple of (face_crops, bounding_boxes)
            - face_crops: List of face tensors (as numpy arrays)
            - bounding_boxes: List of [x1, y1, x2, y2] coordinates
        """
        try:
            img = Image.open(image_path).convert('RGB')

            # Detect faces and get bounding boxes
            boxes, probs = self.mtcnn.detect(img)

            if boxes is None:
                return [], []

            # Extract face crops
            face_crops = []
            bounding_boxes = []

            for box in boxes:
                # Convert box to integers
                x1, y1, x2, y2 = [int(coord) for coord in box]

                # Add margin and ensure within bounds
                margin = 20
                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(img.width, x2 + margin)
                y2 = min(img.height, y2 + margin)

                # Crop face
                face_crop = img.crop((x1, y1, x2, y2))
                face_crops.append(np.array(face_crop))
                bounding_boxes.append([x1, y1, x2, y2])

            return face_crops, bounding_boxes

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return [], []

    def scan_directory(self, directory: str, save_path: str = "data/faces.pkl") -> Dict:
        """
        Scan entire directory and detect all faces

        Args:
            directory: Directory containing images
            save_path: Path to save face data

        Returns:
            Dictionary containing:
            - 'faces': List of face data dicts
            - 'total_images': Total images processed
            - 'total_faces': Total faces detected
        """
        print(f"\n📁 Scanning directory: {directory}")

        # Find all images
        image_paths = self.find_images(directory)
        print(f"✓ Found {len(image_paths)} images")

        if not image_paths:
            return {'faces': [], 'total_images': 0, 'total_faces': 0}

        # Process each image
        face_data = []
        face_id = 0

        for img_path in tqdm(image_paths, desc="Detecting faces"):
            face_crops, bboxes = self.detect_faces(img_path)

            for face_crop, bbox in zip(face_crops, bboxes):
                face_data.append({
                    'face_id': face_id,
                    'image_path': img_path,
                    'bbox': bbox,
                    'face_crop': face_crop,
                    'embedding': None,  # Will be filled later
                    'label': None  # Will be filled during labeling
                })
                face_id += 1

        # Save face data
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(face_data, save_path)

        result = {
            'faces': face_data,
            'total_images': len(image_paths),
            'total_faces': len(face_data)
        }

        print(f"\n✓ Detected {len(face_data)} faces in {len(image_paths)} images")
        print(f"✓ Saved to {save_path}")

        return result
