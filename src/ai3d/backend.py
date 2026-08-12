"""
Client for 3DAIGC-API — the local GPU backend that runs the actual 3D models.

Communicates via HTTP REST API. The 3DAIGC-API wraps TRELLIS, Hunyuan3D,
TripoSR, and other models as API endpoints.
"""

import httpx
import base64
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class GenerationResult:
    """Result from a 3D generation request."""
    success: bool
    model_path: Optional[Path] = None
    format: str = "glb"
    preview_url: Optional[str] = None
    error: Optional[str] = None
    pipeline: Optional[str] = None
    generation_time_s: Optional[float] = None


class BackendClient:
    """HTTP client for the 3DAIGC-API backend."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=300.0)  # 5 min timeout for generation

    def health_check(self) -> bool:
        """Check if the backend is running."""
        try:
            r = self.client.get(f"{self.base_url}/health")
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[dict]:
        """List available 3D generation models."""
        r = self.client.get(f"{self.base_url}/api/models")
        r.raise_for_status()
        return r.json()

    def image_to_3d(
        self,
        image_path: str | Path,
        pipeline: str = "trellis",
        output_dir: str | Path | None = None,
    ) -> GenerationResult:
        """Generate a 3D model from an image.

        Args:
            image_path: Path to the input image.
            pipeline: Which model to use (trellis, instantmesh, triposr, hunyuan3d).
            output_dir: Where to save the output. Defaults to ./output/.

        Returns:
            GenerationResult with the output path and metadata.
        """
        import time

        image_path = Path(image_path)
        if not image_path.exists():
            return GenerationResult(success=False, error=f"Image not found: {image_path}")

        output_dir = Path(output_dir or "./output")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Read and encode image
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode()

        start = time.time()

        try:
            r = self.client.post(
                f"{self.base_url}/api/generate/image-to-3d",
                json={
                    "image": image_b64,
                    "pipeline": pipeline,
                    "output_format": "glb",
                },
            )
            r.raise_for_status()
            data = r.json()

            elapsed = time.time() - start

            # Save the output
            output_path = output_dir / f"{image_path.stem}_{pipeline}.glb"
            if "model_data" in data:
                model_bytes = base64.b64decode(data["model_data"])
                output_path.write_bytes(model_bytes)

            return GenerationResult(
                success=True,
                model_path=output_path,
                format="glb",
                pipeline=pipeline,
                generation_time_s=elapsed,
            )

        except httpx.HTTPError as e:
            return GenerationResult(
                success=False,
                error=str(e),
                pipeline=pipeline,
            )

    def text_to_3d(
        self,
        prompt: str,
        pipeline: str = "trellis",
        output_dir: str | Path | None = None,
    ) -> GenerationResult:
        """Generate a 3D model from a text prompt.

        Note: Most pipelines work best with image input. Text-to-3D
        typically generates an image first, then runs image-to-3D.
        """
        import time

        output_dir = Path(output_dir or "./output")
        output_dir.mkdir(parents=True, exist_ok=True)

        start = time.time()

        try:
            r = self.client.post(
                f"{self.base_url}/api/generate/text-to-3d",
                json={
                    "prompt": prompt,
                    "pipeline": pipeline,
                    "output_format": "glb",
                },
            )
            r.raise_for_status()
            data = r.json()

            elapsed = time.time() - start

            output_path = output_dir / f"{pipeline}_output.glb"
            if "model_data" in data:
                model_bytes = base64.b64decode(data["model_data"])
                output_path.write_bytes(model_bytes)

            return GenerationResult(
                success=True,
                model_path=output_path,
                format="glb",
                pipeline=pipeline,
                generation_time_s=elapsed,
            )

        except httpx.HTTPError as e:
            return GenerationResult(
                success=False,
                error=str(e),
                pipeline=pipeline,
            )
