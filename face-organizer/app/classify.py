"""
KNN-based face classification for semi-supervised learning
Assigns labels to unlabeled faces based on labeled examples
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from typing import Dict, List, Tuple, Optional
import joblib


class FaceClassifier:
    """KNN classifier for face recognition"""

    def __init__(self, n_neighbors: int = 5, confidence_threshold: float = 0.6):
        """
        Initialize KNN classifier

        Args:
            n_neighbors: Number of neighbors to consider
            confidence_threshold: Minimum confidence score to assign label
        """
        self.n_neighbors = n_neighbors
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.label_encoder = {}  # Map label strings to integers
        self.label_decoder = {}  # Map integers back to label strings

    def prepare_training_data(
        self,
        face_data: List[Dict],
        labels: Dict[int, str]
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Prepare training data from labeled faces

        Args:
            face_data: List of face dictionaries with embeddings
            labels: Dictionary mapping face_id to label

        Returns:
            Tuple of (X_train, y_train, labeled_indices)
        """
        X_train = []
        y_train = []
        labeled_indices = []

        for i, face in enumerate(face_data):
            face_id = face['face_id']
            if face_id in labels and face['embedding'] is not None:
                X_train.append(face['embedding'])
                y_train.append(labels[face_id])
                labeled_indices.append(i)

        return np.array(X_train), np.array(y_train), labeled_indices

    def _encode_labels(self, labels: np.ndarray) -> np.ndarray:
        """Convert string labels to integer codes"""
        unique_labels = np.unique(labels)
        self.label_encoder = {label: i for i, label in enumerate(unique_labels)}
        self.label_decoder = {i: label for label, i in self.label_encoder.items()}
        return np.array([self.label_encoder[label] for label in labels])

    def _decode_labels(self, encoded_labels: np.ndarray) -> np.ndarray:
        """Convert integer codes back to string labels"""
        return np.array([self.label_decoder[code] for code in encoded_labels])

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> bool:
        """
        Train KNN classifier

        Args:
            X_train: Training embeddings (n_samples, 512)
            y_train: Training labels

        Returns:
            True if training successful, False otherwise
        """
        if len(X_train) == 0:
            print("❌ No labeled faces to train on")
            return False

        if len(X_train) < self.n_neighbors:
            print(f"⚠️  Warning: Only {len(X_train)} labeled faces, reducing n_neighbors")
            self.n_neighbors = max(1, len(X_train))

        # Encode labels
        y_encoded = self._encode_labels(y_train)

        # Train KNN
        self.model = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            weights='distance',
            metric='euclidean'
        )
        self.model.fit(X_train, y_encoded)

        print(f"✓ KNN trained on {len(X_train)} labeled faces")
        print(f"✓ Unique people: {len(np.unique(y_train))}")

        return True

    def predict_with_confidence(
        self,
        embeddings: np.ndarray
    ) -> List[Tuple[Optional[str], float]]:
        """
        Predict labels with confidence scores

        Args:
            embeddings: Face embeddings to classify (n_samples, 512)

        Returns:
            List of (predicted_label, confidence) tuples
            Returns (None, 0.0) if confidence below threshold
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        # Get probability predictions
        probabilities = self.model.predict_proba(embeddings)

        # Get predictions and confidence scores
        predictions = []
        for probs in probabilities:
            max_prob = np.max(probs)
            if max_prob >= self.confidence_threshold:
                predicted_code = np.argmax(probs)
                predicted_label = self.label_decoder[predicted_code]
                predictions.append((predicted_label, float(max_prob)))
            else:
                predictions.append((None, float(max_prob)))

        return predictions

    def classify_faces(
        self,
        face_data: List[Dict],
        labels: Dict[int, str]
    ) -> Dict[int, Tuple[str, float]]:
        """
        Classify all unlabeled faces

        Args:
            face_data: List of face dictionaries with embeddings
            labels: Existing labels

        Returns:
            Dictionary mapping face_id to (predicted_label, confidence)
        """
        # Prepare training data
        X_train, y_train, labeled_indices = self.prepare_training_data(face_data, labels)

        if len(X_train) == 0:
            print("❌ No labeled faces available for training")
            return {}

        # Train model
        success = self.train(X_train, y_train)
        if not success:
            return {}

        # Prepare unlabeled faces
        unlabeled_faces = []
        unlabeled_indices = []

        for i, face in enumerate(face_data):
            if face['face_id'] not in labels and face['embedding'] is not None:
                unlabeled_faces.append(face['embedding'])
                unlabeled_indices.append(i)

        if not unlabeled_faces:
            print("✓ All faces are already labeled")
            return {}

        # Predict labels
        X_unlabeled = np.array(unlabeled_faces)
        predictions = self.predict_with_confidence(X_unlabeled)

        # Build result dictionary
        results = {}
        assigned_count = 0

        for idx, (label, confidence) in zip(unlabeled_indices, predictions):
            face_id = face_data[idx]['face_id']
            if label is not None:
                results[face_id] = (label, confidence)
                assigned_count += 1

        print(f"\n✓ Classified {assigned_count}/{len(unlabeled_faces)} unlabeled faces")
        print(f"  ({len(unlabeled_faces) - assigned_count} below confidence threshold)")

        return results

    def save_model(self, path: str):
        """Save trained model to disk"""
        if self.model is None:
            raise ValueError("No model to save")

        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'label_decoder': self.label_decoder,
            'n_neighbors': self.n_neighbors,
            'confidence_threshold': self.confidence_threshold
        }
        joblib.dump(model_data, path)
        print(f"✓ Model saved to {path}")

    def load_model(self, path: str):
        """Load trained model from disk"""
        model_data = joblib.load(path)
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.label_decoder = model_data['label_decoder']
        self.n_neighbors = model_data['n_neighbors']
        self.confidence_threshold = model_data['confidence_threshold']
        print(f"✓ Model loaded from {path}")
