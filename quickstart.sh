#!/bin/bash

# Quick Start Script for Brain Stroke Detection Project
# This script sets up and runs the complete pipeline

set -e  # Exit on any error

echo "🧠 Brain Stroke Detection - Quick Start"
echo "========================================"
echo ""

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✅ Virtual environment created"
fi

# Activate venv
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt --prefer-binary
echo "✅ Dependencies installed"

# Run tests
echo ""
echo "🧪 Running tests..."
PYTHONPATH=. venv/bin/pytest tests/ -v
echo "✅ All tests passed"

# Train models
echo ""
echo "🤖 Training models (this may take 1-2 minutes)..."
PYTHONPATH=. venv/bin/python -m src.train
echo "✅ Training complete"

# Show results
echo ""
echo "📊 Results:"
echo "----------"
cat models/model_metadata.json | grep -A 10 "metrics"

echo ""
echo "✨ Setup complete!"
echo ""
echo "🚀 To run the web app:"
echo "   PYTHONPATH=. venv/bin/streamlit run app/app.py"
echo ""
echo "📈 Generated artifacts:"
echo "   - models/best_model.joblib"
echo "   - reports/leaderboard.csv"
echo "   - reports/metrics_by_ratio.json"
echo "   - plots/accuracy_ratio_comparison.png"
