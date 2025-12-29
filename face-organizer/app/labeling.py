"""
Face labeling system with JSON-based storage
Handles manual labeling and label persistence
"""

import json
import os
from typing import Dict, List, Optional
from pathlib import Path


class LabelManager:
    """Manage face labels with JSON persistence"""

    def __init__(self, labels_path: str = "data/labels.json"):
        """
        Initialize label manager

        Args:
            labels_path: Path to JSON file storing labels
        """
        self.labels_path = labels_path
        self.labels = self._load_labels()

    def _load_labels(self) -> Dict[int, str]:
        """Load labels from JSON file"""
        if os.path.exists(self.labels_path):
            with open(self.labels_path, 'r') as f:
                # Convert string keys back to integers
                data = json.load(f)
                return {int(k): v for k, v in data.items()}
        return {}

    def save_labels(self):
        """Save labels to JSON file"""
        os.makedirs(os.path.dirname(self.labels_path), exist_ok=True)
        with open(self.labels_path, 'w') as f:
            # Convert int keys to strings for JSON
            data = {str(k): v for k, v in self.labels.items()}
            json.dump(data, f, indent=2)

    def add_label(self, face_id: int, label: str):
        """
        Add or update label for a face

        Args:
            face_id: Unique face identifier
            label: Person's name/label (e.g., "london uncle")
        """
        # Normalize label (lowercase, strip whitespace)
        label = label.strip().lower()
        self.labels[face_id] = label
        self.save_labels()

    def get_label(self, face_id: int) -> Optional[str]:
        """Get label for a face ID"""
        return self.labels.get(face_id)

    def remove_label(self, face_id: int):
        """Remove label for a face ID"""
        if face_id in self.labels:
            del self.labels[face_id]
            self.save_labels()

    def get_all_labels(self) -> Dict[int, str]:
        """Get all face labels"""
        return self.labels.copy()

    def get_labeled_face_ids(self) -> List[int]:
        """Get list of all labeled face IDs"""
        return list(self.labels.keys())

    def get_unlabeled_count(self, total_faces: int) -> int:
        """Get count of unlabeled faces"""
        return total_faces - len(self.labels)

    def get_unique_labels(self) -> List[str]:
        """Get list of unique person labels"""
        return sorted(list(set(self.labels.values())))

    def get_label_counts(self) -> Dict[str, int]:
        """Get count of faces per label"""
        counts = {}
        for label in self.labels.values():
            counts[label] = counts.get(label, 0) + 1
        return counts

    def export_labels(self, export_path: str):
        """Export labels to a different JSON file"""
        with open(export_path, 'w') as f:
            data = {str(k): v for k, v in self.labels.items()}
            json.dump(data, f, indent=2)
        print(f"✓ Labels exported to {export_path}")

    def import_labels(self, import_path: str, merge: bool = False):
        """
        Import labels from JSON file

        Args:
            import_path: Path to JSON file
            merge: If True, merge with existing labels; if False, replace
        """
        with open(import_path, 'r') as f:
            data = json.load(f)
            imported = {int(k): v for k, v in data.items()}

        if merge:
            self.labels.update(imported)
        else:
            self.labels = imported

        self.save_labels()
        print(f"✓ Labels imported from {import_path}")
