"""
DeepSeek API integration for prompt refinement and pipeline routing.

Uses the OpenAI-compatible API. DeepSeek handles:
1. Prompt refinement — turning vague descriptions into detailed visual specs
2. Pipeline routing — deciding which 3D model to use based on the request
3. Iteration — interpreting user feedback ("make the wings bigger")
"""

import os
from openai import OpenAI


class DeepSeekOrchestrator:
    """LLM brain for the 3D generation pipeline."""

    SYSTEM_PROMPT = """You are a 3D asset generation assistant. Your job is to:

1. Take a user's description and refine it into a detailed visual prompt suitable for image generation.
2. Choose the best 3D generation pipeline based on the request.
3. Handle iteration requests ("make it wider", "add more detail to the back").

Available pipelines:
- trellis: Best geometry detail, artistic/stylized assets. MIT license. ~30s on RTX 5080.
- instantmesh: Good balance of speed and quality. ~10s.
- triposr: Fastest (<1s), vertex colors only, no PBR textures.
- hunyuan3d_shape: Best PBR textures but texture stage needs 21GB VRAM (won't fit 5080).

Respond in JSON format:
{
    "refined_prompt": "detailed visual description for image generation",
    "pipeline": "trellis|instantmesh|triposr",
    "negative_prompt": "what to avoid",
    "reasoning": "why this pipeline was chosen"
}
"""

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        self.client = OpenAI(
            api_key=api_key or os.environ.get("DEEPSEEK_API_KEY"),
            base_url=base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )

    def refine_prompt(self, user_prompt: str) -> dict:
        """Refine a user prompt and choose the best pipeline."""
        import json

        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=500,
        )

        content = response.choices[0].message.content
        # Extract JSON from the response (may be wrapped in markdown)
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        return json.loads(content.strip())

    def handle_iteration(self, original_prompt: str, feedback: str) -> dict:
        """Handle user feedback for iteration."""
        import json

        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"Original request: {original_prompt}"},
                {"role": "user", "content": f"Feedback for revision: {feedback}"},
            ],
            temperature=0.7,
            max_tokens=500,
        )

        content = response.choices[0].message.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        return json.loads(content.strip())
