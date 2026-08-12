#!/bin/bash
# One-command setup for AI 3D Orchestrator on RTX 5080
# Run this on your PC (Linux or WSL2)

set -e

echo "============================================"
echo " AI 3D Orchestrator — Setup for RTX 5080"
echo "============================================"
echo ""

# --- Check prerequisites ---
echo "🔍 Checking prerequisites..."

if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Install Python 3.10+ first."
    exit 1
fi

if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ NVIDIA drivers not found. Install CUDA 12.4+ drivers first."
    exit 1
fi

echo "   GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "   VRAM: $(nvidia-smi --query-gpu=memory.total --format=csv,noheader)"
echo "   Python: $(python3 --version)"

# --- Check Docker ---
if ! command -v docker &> /dev/null; then
    echo "⚠️  Docker not found. Install Docker for the 3D backend:"
    echo "   https://docs.docker.com/engine/install/ubuntu/"
    echo ""
    echo "   Then install NVIDIA Container Toolkit:"
    echo "   https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
    exit 1
fi

# --- Install Python package ---
echo ""
echo "📦 Installing ai-3d-orchestrator..."
pip install -e .

# --- Set up DeepSeek API key ---
echo ""
if [ -z "$DEEPSEEK_API_KEY" ]; then
    echo "⚠️  DEEPSEEK_API_KEY not set."
    echo "   Get one at https://platform.deepseek.com/api_keys"
    echo "   Then run: export DEEPSEEK_API_KEY=your-key"
    echo "   Or add it to ~/.bashrc for persistence."
else
    echo "✅ DEEPSEEK_API_KEY found"
fi

# --- Clone and set up 3DAIGC-API ---
echo ""
echo "📦 Setting up 3DAIGC-API backend..."

if [ ! -d "3DAIGC-API" ]; then
    git clone https://github.com/FishWoWater/3DAIGC-API.git
fi

cd 3DAIGC-API

# Build Docker image
echo "   Building Docker image (this may take 10-20 minutes)..."
docker compose build

cd ..

# --- Done ---
echo ""
echo "============================================"
echo " ✅ Setup complete!"
echo "============================================"
echo ""
echo "To start the backend:"
echo "   cd 3DAIGC-API && docker compose up -d"
echo ""
echo "To generate your first 3D model:"
echo "   ai3d generate 'a wooden chair with carved legs'"
echo ""
echo "To check health:"
echo "   ai3d health"
