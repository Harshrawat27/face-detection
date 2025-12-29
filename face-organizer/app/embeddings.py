"""
Face embedding generation using FaceNet (InceptionResnetV1)
Optimized for Apple Silicon with MPS acceleration
"""

import torch
from facenet_pytorch import InceptionResnetV1
import numpy as np
from typing import List, Optional
from PIL import Image


class FaceEmbedder:
    """Generate 512-D face embeddings using pre-trained FaceNet model"""

    def __init__(self):
        """Initialize the embedding model with MPS/CPU support"""
        # Detect available device (MPS for Apple Silicon, else CPU)
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("✓ Using Apple Metal Performance Shaders (MPS)")
        else:
            self.device = torch.device("cpu")
            print("✓ Using CPU")

        # Load pre-trained FaceNet model (VGGFace2)
        self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        print("✓ FaceNet model loaded (InceptionResnetV1 - VGGFace2)")

    def get_embedding(self, face_tensor: torch.Tensor) -> np.ndarray:
        """
        Generate embedding for a single face

        Args:
            face_tensor: Preprocessed face tensor (1, 3, 160, 160)

        Returns:
            512-D embedding as numpy array
        """
        with torch.no_grad():
            face_tensor = face_tensor.to(self.device)
            embedding = self.model(face_tensor)
            return embedding.cpu().numpy().flatten()

    def get_embeddings_batch(self, face_tensors: List[torch.Tensor]) -> np.ndarray:
        """
        Generate embeddings for multiple faces (batched for efficiency)

        Args:
            face_tensors: List of preprocessed face tensors

        Returns:
            Array of shape (n_faces, 512) containing embeddings
        """
        if not face_tensors:
            return np.array([])

        with torch.no_grad():
            # Stack tensors into batch
            batch = torch.stack(face_tensors).to(self.device)
            embeddings = self.model(batch)
            return embeddings.cpu().numpy()

    def preprocess_face(self, face_img: Image.Image, target_size: tuple = (160, 160)) -> torch.Tensor:
        """
        Preprocess face image for embedding generation

        Args:
            face_img: PIL Image of detected face
            target_size: Target size for FaceNet (160x160)

        Returns:
            Preprocessed tensor ready for model
        """
        # Resize to 160x160 (FaceNet input size)
        face_img = face_img.resize(target_size, Image.Resampling.LANCZOS)

        # Convert to numpy array and normalize to [-1, 1]
        face_array = np.array(face_img).astype(np.float32)
        face_array = (face_array - 127.5) / 128.0

        # Convert to tensor (C, H, W)
        face_tensor = torch.from_numpy(face_array).permute(2, 0, 1)

        # Add batch dimension (1, C, H, W)
        face_tensor = face_tensor.unsqueeze(0)

        return face_tensor
