"""Smoke test for the orchestrator — run on the PC after setup."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ai3d.llm import DeepSeekOrchestrator
from ai3d.backend import BackendClient


def test_llm_refine():
    """Test that DeepSeek can refine a prompt."""
    orch = DeepSeekOrchestrator()
    result = orch.refine_prompt("a simple wooden chair")
    assert "refined_prompt" in result
    assert "pipeline" in result
    assert result["pipeline"] in ("trellis", "instantmesh", "triposr")
    print(f"✅ LLM refine: {result['pipeline']} — {result['refined_prompt'][:80]}...")


def test_backend_health():
    """Test that the backend is reachable."""
    client = BackendClient()
    if client.health_check():
        print("✅ Backend health: OK")
    else:
        print("⚠️  Backend not running (expected if Docker isn't up)")


if __name__ == "__main__":
    print("🔍 Running smoke tests...\n")
    test_backend_health()

    import os
    if os.environ.get("DEEPSEEK_API_KEY"):
        test_llm_refine()
    else:
        print("⚠️  DEEPSEEK_API_KEY not set — skipping LLM test")
        print("   Set it with: export DEEPSEEK_API_KEY=your-key")

    print("\n✅ Smoke tests complete!")
