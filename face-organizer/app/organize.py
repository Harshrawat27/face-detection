"""
Folder organization system
Creates folders per person and copies images (supports multi-person photos)
"""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Set
from collections import defaultdict
from tqdm import tqdm


class PhotoOrganizer:
    """Organize photos into folders based on detected people"""

    def __init__(self, output_dir: str = "output"):
        """
        Initialize organizer

        Args:
            output_dir: Base directory for organized photos
        """
        self.output_dir = output_dir

    def create_person_folders(self, labels: List[str]):
        """
        Create folders for each person

        Args:
            labels: List of unique person names
        """
        os.makedirs(self.output_dir, exist_ok=True)

        for label in labels:
            folder_path = os.path.join(self.output_dir, label)
            os.makedirs(folder_path, exist_ok=True)

        print(f"✓ Created {len(labels)} person folders in {self.output_dir}")

    def organize_photos(
        self,
        face_data: List[Dict],
        labels: Dict[int, str],
        copy_mode: bool = True
    ) -> Dict[str, Dict]:
        """
        Organize photos into folders based on face labels

        Args:
            face_data: List of face dictionaries
            labels: Dictionary mapping face_id to label
            copy_mode: If True, copy files; if False, move files

        Returns:
            Statistics dictionary with counts per person
        """
        # Group faces by image path
        image_to_people = defaultdict(set)

        for face in face_data:
            face_id = face['face_id']
            if face_id in labels:
                image_path = face['image_path']
                person = labels[face_id]
                image_to_people[image_path].add(person)

        if not image_to_people:
            print("❌ No labeled faces to organize")
            print(f"   Total faces: {len(face_data)}")
            print(f"   Faces with labels: {len(labels)}")
            if len(labels) > 0:
                print(f"   Sample labels: {list(labels.items())[:3]}")
            return {}

        # Get unique people and create folders
        all_people = set()
        for people in image_to_people.values():
            all_people.update(people)

        self.create_person_folders(sorted(all_people))

        # Track statistics
        stats = defaultdict(lambda: {'count': 0, 'images': []})
        operation = "Copying" if copy_mode else "Moving"

        # Copy/move images to appropriate folders
        for image_path, people in tqdm(image_to_people.items(), desc=f"{operation} photos"):
            if not os.path.exists(image_path):
                print(f"⚠️  Warning: Image not found: {image_path}")
                continue

            # Get filename
            filename = Path(image_path).name

            # Copy to each person's folder
            for person in people:
                dest_folder = os.path.join(self.output_dir, person)
                dest_path = os.path.join(dest_folder, filename)

                # Handle duplicate filenames
                if os.path.exists(dest_path):
                    base, ext = os.path.splitext(filename)
                    counter = 1
                    while os.path.exists(dest_path):
                        new_filename = f"{base}_{counter}{ext}"
                        dest_path = os.path.join(dest_folder, new_filename)
                        counter += 1

                # Copy or move file
                try:
                    if copy_mode:
                        shutil.copy2(image_path, dest_path)
                    else:
                        shutil.move(image_path, dest_path)

                    stats[person]['count'] += 1
                    stats[person]['images'].append(dest_path)

                except Exception as e:
                    print(f"❌ Error processing {image_path}: {e}")

        # Print summary
        print(f"\n✓ Organization complete!")
        print(f"✓ Output directory: {self.output_dir}\n")

        print("📊 Summary:")
        for person, data in sorted(stats.items()):
            print(f"   {person}: {data['count']} images")

        return dict(stats)

    def generate_report(
        self,
        stats: Dict[str, Dict],
        report_path: str = None
    ) -> str:
        """
        Generate text report of organization results

        Args:
            stats: Statistics from organize_photos()
            report_path: Optional path to save report

        Returns:
            Report text
        """
        if report_path is None:
            report_path = os.path.join(self.output_dir, "organization_report.txt")

        # Ensure output directory exists
        os.makedirs(os.path.dirname(report_path), exist_ok=True)

        total_images = sum(data['count'] for data in stats.values())

        report_lines = [
            "=" * 60,
            "PHOTO ORGANIZATION REPORT",
            "=" * 60,
            f"\nTotal people: {len(stats)}",
            f"Total images organized: {total_images}",
            "\n" + "-" * 60,
            "\nPer-Person Breakdown:",
            "-" * 60,
        ]

        for person, data in sorted(stats.items(), key=lambda x: x[1]['count'], reverse=True):
            report_lines.append(f"\n{person}:")
            report_lines.append(f"  Images: {data['count']}")
            report_lines.append(f"  Folder: {self.output_dir}/{person}/")

        report_lines.append("\n" + "=" * 60)

        report_text = "\n".join(report_lines)

        # Save report
        with open(report_path, 'w') as f:
            f.write(report_text)

        print(f"\n✓ Report saved to {report_path}")

        return report_text

    def cleanup_empty_folders(self):
        """Remove empty person folders"""
        if not os.path.exists(self.output_dir):
            return

        removed = 0
        for folder_name in os.listdir(self.output_dir):
            folder_path = os.path.join(self.output_dir, folder_name)
            if os.path.isdir(folder_path):
                # Check if folder is empty
                if not os.listdir(folder_path):
                    os.rmdir(folder_path)
                    removed += 1

        if removed > 0:
            print(f"✓ Removed {removed} empty folders")
