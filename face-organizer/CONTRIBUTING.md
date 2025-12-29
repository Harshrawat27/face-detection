# Contributing to Face Organizer

Thank you for your interest in contributing to Face Organizer! This document provides guidelines and instructions for contributing.

## 🤝 How to Contribute

### Reporting Bugs

If you find a bug, please open an issue with:
- **Clear title**: Brief description of the bug
- **Steps to reproduce**: Detailed steps to recreate the issue
- **Expected behavior**: What should happen
- **Actual behavior**: What actually happens
- **Environment**: OS version, Python version, hardware specs
- **Screenshots**: If applicable

### Suggesting Features

Feature requests are welcome! Please include:
- **Use case**: Why is this feature needed?
- **Proposed solution**: How should it work?
- **Alternatives**: Have you considered other approaches?

### Code Contributions

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**
   - Follow existing code style
   - Add comments for complex logic
   - Update documentation if needed
4. **Test your changes**
   - Ensure all existing features still work
   - Test on your local machine
5. **Commit with clear messages**
   ```bash
   git commit -m "Add: brief description of changes"
   ```
6. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```
7. **Open a Pull Request**
   - Describe what you changed and why
   - Link any related issues

## 📋 Code Style Guidelines

### Python Code
- Follow PEP 8 style guide
- Use meaningful variable names
- Add docstrings to functions and classes
- Keep functions focused and small
- Use type hints where helpful

### Example:
```python
def detect_faces(self, image_path: str) -> Tuple[List[np.ndarray], List[List[int]]]:
    """
    Detect all faces in an image

    Args:
        image_path: Path to image file

    Returns:
        Tuple of (face_crops, bounding_boxes)
    """
    # Implementation here
    pass
```

### Comments
- Explain **why**, not **what** (code shows what)
- Use comments for complex algorithms
- Keep comments up-to-date with code changes

## 🧪 Testing

While we don't have automated tests yet, please:
- Test your changes with various photo collections
- Verify performance on larger datasets
- Check edge cases (no faces, many faces, poor quality images)
- Test on different hardware if possible

## 🎯 Areas for Contribution

### High Priority
- [ ] Automated tests (unit tests, integration tests)
- [ ] Performance optimizations for large datasets
- [ ] Support for more image formats
- [ ] Batch processing improvements
- [ ] Memory usage optimization

### Medium Priority
- [ ] Advanced filtering options in UI
- [ ] Face clustering improvements
- [ ] Export/import functionality for labels
- [ ] Duplicate photo detection
- [ ] Face quality assessment

### Nice to Have
- [ ] Docker support
- [ ] CLI interface alongside web UI
- [ ] Windows/Linux optimization guides
- [ ] Video support (extract frames)
- [ ] Face blur for privacy

## 🔧 Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/face-organizer.git
cd face-organizer

# Setup development environment
./setup.sh

# Create a new branch
git checkout -b feature/my-feature

# Make changes and test
source venv/bin/activate
streamlit run app/main.py

# Commit and push
git add .
git commit -m "Description of changes"
git push origin feature/my-feature
```

## 📝 Documentation

When adding features:
- Update README.md if user-facing
- Update QUICKSTART.md for workflow changes
- Add docstrings to new functions
- Update architecture diagrams if needed

## 🐛 Bug Fix Process

1. Create an issue describing the bug
2. Reference the issue in your PR (e.g., "Fixes #123")
3. Include before/after behavior description
4. Test that the fix doesn't break other features

## 💡 Questions?

- Open an issue with the "question" label
- Check existing issues for similar questions
- Be specific about what you're trying to achieve

## 📜 Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the code, not the person
- Help newcomers get started
- Follow open source best practices

## 🏆 Recognition

All contributors will be recognized in the project README. Thank you for making Face Organizer better!

---

**Happy Contributing!** 🎉
