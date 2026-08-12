"""
Main orchestrator — ties DeepSeek LLM + local GPU backend together.

Flow:
1. User provides a text prompt
2. DeepSeek refines it and chooses the best pipeline
3. (Optional) Generate a reference image via SDXL/Flux
4. Send to 3DAIGC-API for 3D generation
5. Return the .glb file
"""

import json
from pathlib import Path
from typing import Optional

from .llm import DeepSeekOrchestrator
from .backend import BackendClient, GenerationResult


class Pipeline:
    """Full text-to-3D pipeline with LLM orchestration."""

    def __init__(
        self,
        deepseek_api_key: str | None = None,
        backend_url: str = "http://localhost:8000",
        output_dir: str | Path = "./output",
    ):
        self.llm = DeepSeekOrchestrator(api_key=deepseek_api_key)
        self.backend = BackendClient(base_url=backend_url)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def check_health(self) -> dict:
        """Check if all components are ready."""
        return {
            "deepseek": bool(self.llm.client.api_key),
            "backend": self.backend.health_check(),
            "output_dir": str(self.output_dir),
        }

    def generate(
        self,
        prompt: str,
        pipeline: str | None = None,
        image_path: str | Path | None = None,
        verbose: bool = False,
    ) -> GenerationResult:
        """Generate a 3D model from a text prompt.

        Args:
            prompt: User's description of what to generate.
            pipeline: Force a specific pipeline. If None, DeepSeek chooses.
            image_path: Optional reference image. If None, text-only flow.
            verbose: Print progress.

        Returns:
            GenerationResult with the output path.
        """
        # Step 1: Refine the prompt with DeepSeek
        if verbose:
            print(f"🧠 DeepSeek: refining prompt...")

        refined = self.llm.refine_prompt(prompt)
        chosen_pipeline = pipeline or refined.get("pipeline", "trellis")

        if verbose:
            print(f"   Refined: {refined['refined_prompt'][:100]}...")
            print(f"   Pipeline: {chosen_pipeline}")
            print(f"   Reason: {refined.get('reasoning', 'N/A')}")

        # Step 2: Generate 3D
        if verbose:
            print(f"🎨 Generating 3D model with {chosen_pipeline}...")

        if image_path:
            result = self.backend.image_to_3d(
                image_path=image_path,
                pipeline=chosen_pipeline,
                output_dir=self.output_dir,
            )
        else:
            result = self.backend.text_to_3d(
                prompt=refined["refined_prompt"],
                pipeline=chosen_pipeline,
                output_dir=self.output_dir,
            )

        if verbose and result.success:
            print(f"✅ Done! {result.model_path}")
            print(f"   Time: {result.generation_time_s:.1f}s")
        elif verbose and not result.success:
            print(f"❌ Failed: {result.error}")

        return result

    def iterate(
        self,
        original_prompt: str,
        feedback: str,
        previous_pipeline: str | None = None,
        verbose: bool = False,
    ) -> GenerationResult:
        """Iterate on a previous generation based on user feedback.

        Args:
            original_prompt: The original generation prompt.
            feedback: User feedback ("make the wings bigger").
            previous_pipeline: The pipeline used last time.
            verbose: Print progress.
        """
        if verbose:
            print(f"🔄 Iterating: {feedback}")

        refined = self.llm.handle_iteration(original_prompt, feedback)
        chosen_pipeline = previous_pipeline or refined.get("pipeline", "trellis")

        if verbose:
            print(f"   Refined: {refined['refined_prompt'][:100]}...")
            print(f"   Pipeline: {chosen_pipeline}")

        result = self.backend.text_to_3d(
            prompt=refined["refined_prompt"],
            pipeline=chosen_pipeline,
            output_dir=self.output_dir,
        )

        if verbose and result.success:
            print(f"✅ Done! {result.model_path}")
        elif verbose and not result.success:
            print(f"❌ Failed: {result.error}")

        return result
