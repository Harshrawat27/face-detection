#!/bin/bash

# Face Organizer Launch Script
# Quick launcher for the Streamlit application

set -e

echo "🚀 Launching Face Organizer..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "   Please run ./setup.sh first"
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Check if dependencies are installed
if ! python -c "import streamlit" 2>/dev/null; then
    echo "❌ Dependencies not installed!"
    echo "   Please run ./setup.sh first"
    exit 1
fi

# Launch Streamlit app
echo "✓ Starting Streamlit app..."
echo "✓ Browser will open at http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the application"
echo ""

streamlit run app/main.py
