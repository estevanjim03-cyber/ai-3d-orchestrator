# AI 3D Orchestrator

LLM-powered 3D asset generation pipeline. DeepSeek handles prompt understanding and iteration; your local GPU (RTX 5080) runs the actual 3D generation via Open3DStudio/3DAIGC-API.

## Architecture

```
User prompt → DeepSeek API (refinement) → 3DAIGC-API (local GPU) → .glb output
```

## Quick Start (on your RTX 5080 PC)

```bash
# 1. Clone
git clone https://github.com/estevanjim03-cyber/ai-3d-orchestrator.git
cd ai-3d-orchestrator

# 2. Install
pip install -e .

# 3. Set API key
export DEEPSEEK_API_KEY=your-key

# 4. Start the 3D backend (separate terminal)
docker compose up -d

# 5. Generate!
python -m ai3d generate "a cyberpunk samurai helmet with neon blue accents"
```

## Requirements

- **GPU:** NVIDIA RTX 5080 (16GB VRAM) or better
- **OS:** Linux (Ubuntu 22.04+ recommended) or Windows with WSL2
- **CUDA:** 12.4+
- **Docker:** For 3DAIGC-API backend
- **DeepSeek API key:** For LLM orchestration

## Project Structure

```
ai-3d-orchestrator/
├── src/ai3d/
│   ├── __init__.py
│   ├── orchestrator.py    # Main pipeline: prompt → 3D model
│   ├── llm.py             # DeepSeek API integration
│   ├── backend.py         # 3DAIGC-API client
│   └── cli.py             # Command-line interface
├── config/
│   └── models.yaml        # Model selection and VRAM budgets
├── scripts/
│   ├── setup.sh           # One-command setup for RTX 5080
│   └── test_generation.py # Smoke test
├── tests/
├── docker-compose.yml     # 3DAIGC-API backend
├── pyproject.toml
└── README.md
```
