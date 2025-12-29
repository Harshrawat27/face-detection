#!/bin/bash

# Face Organizer Setup Script
# Automates virtual environment creation and dependency installation

set -e  # Exit on error

echo "🎯 Face Organizer Setup"
echo "======================="
echo ""

# Check Python version
echo "📋 Checking Python version..."
PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
echo "   Found: Python $PYTHON_VERSION"

# Check if Python 3.10+ is available
if ! python -c 'import sys; assert sys.version_info >= (3,10)' 2>/dev/null; then
    echo "❌ Error: Python 3.10 or higher is required"
    echo "   Please install Python 3.10+ and try again"
    exit 1
fi

echo "   ✓ Python version OK"
echo ""

# Create virtual environment
echo "📦 Creating virtual environment..."
if [ -d "venv" ]; then
    echo "   ⚠️  Virtual environment already exists"
    read -p "   Delete and recreate? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf venv
        python -m venv venv
        echo "   ✓ Virtual environment recreated"
    else
        echo "   Using existing virtual environment"
    fi
else
    python -m venv venv
    echo "   ✓ Virtual environment created"
fi
echo ""

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate
echo "   ✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip > /dev/null
echo "   ✓ pip upgraded"
echo ""

# Install dependencies
echo "📥 Installing dependencies..."
echo "   (This may take 2-5 minutes)"
pip install -r requirements.txt
echo "   ✓ Dependencies installed"
echo ""

# Verify PyTorch MPS support
echo "🔍 Verifying Apple Silicon (MPS) support..."
MPS_AVAILABLE=$(python -c "import torch; print(torch.backends.mps.is_available())" 2>/dev/null || echo "False")

if [ "$MPS_AVAILABLE" = "True" ]; then
    echo "   ✅ MPS (Metal Performance Shaders) is available!"
    echo "   Your Mac will use GPU acceleration for fast processing"
else
    echo "   ⚠️  MPS not available - will use CPU (slower)"
    echo "   This is normal for Intel Macs or if MPS support is not configured"
fi
echo ""

# Create data directory
echo "📁 Setting up data directory..."
mkdir -p data
echo "   ✓ Data directory ready"
echo ""

# Success message
echo "✅ Setup Complete!"
echo ""
echo "🚀 To start the application:"
echo "   1. Activate the virtual environment:"
echo "      source venv/bin/activate"
echo ""
echo "   2. Run the Streamlit app:"
echo "      streamlit run app/main.py"
echo ""
echo "   The app will open in your browser at http://localhost:8501"
echo ""
echo "📖 Need help? Check README.md for detailed instructions"
echo ""
