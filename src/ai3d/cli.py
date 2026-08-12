"""
CLI for AI 3D Orchestrator.

Usage:
    ai3d generate "a cyberpunk samurai helmet"
    ai3d iterate "make the visor wider"
    ai3d health
    ai3d models
"""

import click
from pathlib import Path

from .orchestrator import Pipeline


@click.group()
@click.option("--backend-url", default="http://localhost:8000", help="3DAIGC-API URL")
@click.option("--output-dir", default="./output", help="Output directory")
@click.pass_context
def cli(ctx, backend_url, output_dir):
    """AI 3D Orchestrator — DeepSeek + local GPU 3D generation."""
    ctx.ensure_object(dict)
    ctx.obj["pipeline"] = Pipeline(
        backend_url=backend_url,
        output_dir=output_dir,
    )


@cli.command()
@click.argument("prompt")
@click.option("--pipeline", "-p", help="Force a specific pipeline (trellis, instantmesh, triposr)")
@click.option("--image", "-i", help="Reference image path")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def generate(ctx, prompt, pipeline, image, verbose):
    """Generate a 3D model from a text prompt."""
    pipe: Pipeline = ctx.obj["pipeline"]
    result = pipe.generate(
        prompt=prompt,
        pipeline=pipeline,
        image_path=image,
        verbose=verbose or True,
    )

    if result.success:
        click.echo(f"\n✅ Model saved: {result.model_path}")
        click.echo(f"   Pipeline: {result.pipeline}")
        click.echo(f"   Time: {result.generation_time_s:.1f}s")
    else:
        click.echo(f"\n❌ Failed: {result.error}", err=True)
        raise SystemExit(1)


@cli.command()
@click.argument("feedback")
@click.option("--original", "-o", help="Original prompt (reads from last session if omitted)")
@click.option("--pipeline", "-p", help="Force pipeline")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def iterate(ctx, feedback, original, pipeline, verbose):
    """Iterate on the last generation with feedback."""
    pipe: Pipeline = ctx.obj["pipeline"]

    if not original:
        # Try to read from session file
        session_file = Path(pipe.output_dir) / ".last_prompt"
        if session_file.exists():
            original = session_file.read_text().strip()
        else:
            click.echo("No previous session found. Use --original to specify.", err=True)
            raise SystemExit(1)

    result = pipe.iterate(
        original_prompt=original,
        feedback=feedback,
        previous_pipeline=pipeline,
        verbose=verbose or True,
    )

    if result.success:
        click.echo(f"\n✅ Model saved: {result.model_path}")
    else:
        click.echo(f"\n❌ Failed: {result.error}", err=True)
        raise SystemExit(1)


@cli.command()
@click.pass_context
def health(ctx):
    """Check if all components are ready."""
    pipe: Pipeline = ctx.obj["pipeline"]
    status = pipe.check_health()

    click.echo("🔍 Health Check:")
    for component, ready in status.items():
        icon = "✅" if ready else "❌"
        click.echo(f"   {icon} {component}: {ready}")


@cli.command()
@click.pass_context
def models(ctx):
    """List available 3D generation models on the backend."""
    pipe: Pipeline = ctx.obj["pipeline"]

    if not pipe.backend.health_check():
        click.echo("❌ Backend not running. Start with: docker compose up -d", err=True)
        raise SystemExit(1)

    models = pipe.backend.list_models()
    click.echo("📦 Available models:")
    for model in models:
        click.echo(f"   - {model}")


def main():
    cli()


if __name__ == "__main__":
    main()
