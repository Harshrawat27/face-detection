"""
Unsupervised face clustering using DBSCAN
Automatically groups similar faces without manual labeling
"""

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import json
import os


class FaceClusterer:
    """Automatically cluster faces by similarity"""

    def __init__(self, eps: float = 0.5, min_samples: int = 3):
        """
        Initialize face clusterer

        Args:
            eps: Maximum distance between faces in same cluster (lower = stricter)
            min_samples: Minimum faces needed to form a cluster
        """
        self.eps = eps
        self.min_samples = min_samples
        self.clusters = None
        self.cluster_names = {}  # Map cluster_id to user-assigned name

    def cluster_faces(
        self,
        face_data: List[Dict],
        eps: Optional[float] = None,
        min_samples: Optional[int] = None
    ) -> Dict[int, List[int]]:
        """
        Cluster faces using DBSCAN

        Args:
            face_data: List of face dictionaries with embeddings
            eps: Override default eps value
            min_samples: Override default min_samples

        Returns:
            Dictionary mapping cluster_id to list of face_ids
        """
        if eps is not None:
            self.eps = eps
        if min_samples is not None:
            self.min_samples = min_samples

        # Extract embeddings
        embeddings = []
        face_ids = []

        for face in face_data:
            if face['embedding'] is not None:
                embeddings.append(face['embedding'])
                face_ids.append(face['face_id'])

        if len(embeddings) == 0:
            print("❌ No embeddings found for clustering")
            return {}

        # Normalize embeddings (important for distance-based clustering)
        embeddings = np.array(embeddings)
        embeddings_normalized = normalize(embeddings, norm='l2')

        # Perform DBSCAN clustering
        clusterer = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric='euclidean'
        )

        cluster_labels = clusterer.fit_predict(embeddings_normalized)

        # Group faces by cluster
        clusters = defaultdict(list)
        noise_count = 0

        for face_id, cluster_id in zip(face_ids, cluster_labels):
            if cluster_id == -1:  # Noise/outliers
                noise_count += 1
            else:
                clusters[int(cluster_id)].append(face_id)

        # Store clusters
        self.clusters = dict(clusters)

        print(f"\n✓ Clustering complete!")
        print(f"  Found {len(clusters)} person clusters")
        print(f"  Noise/outliers: {noise_count} faces")

        # Show cluster sizes
        cluster_sizes = sorted([len(faces) for faces in clusters.values()], reverse=True)
        if cluster_sizes:
            print(f"  Largest cluster: {cluster_sizes[0]} faces")
            print(f"  Average cluster size: {np.mean(cluster_sizes):.1f} faces")

        return self.clusters

    def get_cluster_representatives(
        self,
        face_data: List[Dict],
        clusters: Dict[int, List[int]]
    ) -> Dict[int, int]:
        """
        Get one representative face per cluster (the most central face)

        Args:
            face_data: List of face dictionaries
            clusters: Dictionary mapping cluster_id to face_ids

        Returns:
            Dictionary mapping cluster_id to representative face_id
        """
        representatives = {}
        face_dict = {f['face_id']: f for f in face_data}

        for cluster_id, face_ids in clusters.items():
            # Get embeddings for this cluster
            cluster_embeddings = np.array([
                face_dict[fid]['embedding'] for fid in face_ids
            ])

            # Find centroid
            centroid = np.mean(cluster_embeddings, axis=0)

            # Find face closest to centroid
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            closest_idx = np.argmin(distances)

            representatives[cluster_id] = face_ids[closest_idx]

        return representatives

    def get_cluster_stats(self, clusters: Dict[int, List[int]]) -> Dict:
        """Get statistics about clusters"""
        cluster_sizes = [len(faces) for faces in clusters.values()]

        return {
            'num_clusters': len(clusters),
            'total_faces': sum(cluster_sizes),
            'largest_cluster': max(cluster_sizes) if cluster_sizes else 0,
            'smallest_cluster': min(cluster_sizes) if cluster_sizes else 0,
            'average_size': np.mean(cluster_sizes) if cluster_sizes else 0,
            'median_size': np.median(cluster_sizes) if cluster_sizes else 0
        }

    def merge_clusters(
        self,
        cluster_id_1: int,
        cluster_id_2: int,
        clusters: Dict[int, List[int]]
    ) -> Dict[int, List[int]]:
        """
        Merge two clusters into one

        Args:
            cluster_id_1: First cluster ID
            cluster_id_2: Second cluster ID (will be merged into first)
            clusters: Current clusters dictionary

        Returns:
            Updated clusters dictionary
        """
        if cluster_id_1 not in clusters or cluster_id_2 not in clusters:
            print(f"❌ Invalid cluster IDs: {cluster_id_1}, {cluster_id_2}")
            return clusters

        # Merge cluster 2 into cluster 1
        clusters[cluster_id_1].extend(clusters[cluster_id_2])
        del clusters[cluster_id_2]

        print(f"✓ Merged cluster {cluster_id_2} into {cluster_id_1}")
        print(f"  New size: {len(clusters[cluster_id_1])} faces")

        return clusters

    def assign_cluster_name(self, cluster_id: int, name: str):
        """
        Assign a name to a cluster

        Args:
            cluster_id: Cluster ID
            name: Person's name
        """
        # Normalize name
        name = name.strip().lower()
        self.cluster_names[cluster_id] = name

    def get_cluster_name(self, cluster_id: int) -> Optional[str]:
        """Get name assigned to cluster"""
        return self.cluster_names.get(cluster_id)

    def save_clusters(
        self,
        clusters: Dict[int, List[int]],
        save_path: str = "data/clusters.json"
    ):
        """Save clusters to JSON file"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        data = {
            'clusters': {str(k): v for k, v in clusters.items()},
            'cluster_names': {str(k): v for k, v in self.cluster_names.items()},
            'parameters': {
                'eps': self.eps,
                'min_samples': self.min_samples
            }
        }

        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"✓ Clusters saved to {save_path}")

    def load_clusters(self, load_path: str = "data/clusters.json") -> Dict[int, List[int]]:
        """Load clusters from JSON file"""
        if not os.path.exists(load_path):
            return {}

        with open(load_path, 'r') as f:
            data = json.load(f)

        clusters = {int(k): v for k, v in data['clusters'].items()}
        self.cluster_names = {int(k): v for k, v in data.get('cluster_names', {}).items()}

        if 'parameters' in data:
            self.eps = data['parameters']['eps']
            self.min_samples = data['parameters']['min_samples']

        print(f"✓ Loaded {len(clusters)} clusters from {load_path}")

        return clusters

    def get_images_for_cluster(
        self,
        cluster_id: int,
        clusters: Dict[int, List[int]],
        face_data: List[Dict]
    ) -> List[str]:
        """
        Get all unique image paths for a cluster

        Args:
            cluster_id: Cluster ID
            clusters: Clusters dictionary
            face_data: Face data list

        Returns:
            List of unique image paths
        """
        if cluster_id not in clusters:
            return []

        face_ids = clusters[cluster_id]
        face_dict = {f['face_id']: f for f in face_data}

        # Get unique image paths
        image_paths = set()
        for face_id in face_ids:
            if face_id in face_dict:
                image_paths.add(face_dict[face_id]['image_path'])

        return sorted(list(image_paths))
