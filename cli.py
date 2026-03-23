"""CLI entry point for the blockchain fraud detection pipeline."""

import logging
import sys

import click

from src.models import registry
from src.pipeline import Pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

VALID_VIZ_TYPES = ["all", "distributions", "tuning", "evaluation", "features"]


@click.group()
@click.option("--config", default="config/default.yaml", help="Path to YAML config file.")
@click.pass_context
def main(ctx: click.Context, config: str) -> None:
    """Blockchain Fraud Detection Pipeline."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = config


@main.command()
@click.option("--model", required=True, help="Model name (random_forest, xgboost, lightgbm, catboost, mlp, logistic_regression, stacking) or 'all'.")
@click.pass_context
def train(ctx: click.Context, model: str) -> None:
    """Train a model with hyperparameter tuning."""
    pipe = _make_pipeline(ctx)
    pipe.prepare_data()

    if model == "all":
        click.echo("Training all models...")
        results = pipe.train_all()
        for name, r in results.items():
            click.echo(f"  {name}: best_score={r['best_score']:.4f}, best_params={r['best_params']}")
    else:
        _validate_model_name(model)
        click.echo(f"Training {model}...")
        r = pipe.train(model)
        click.echo(f"  best_score={r['best_score']:.4f}, best_params={r['best_params']}")

    click.echo("Models saved to outputs/models/")


@main.command()
@click.option("--model", required=True, help="Model name or 'all'.")
@click.pass_context
def evaluate(ctx: click.Context, model: str) -> None:
    """Evaluate a trained model on the test set."""
    pipe = _make_pipeline(ctx)
    pipe.prepare_data()

    if model == "all":
        names = registry.list_models()
    else:
        _validate_model_name(model)
        names = [model]

    for name in names:
        try:
            m = pipe.evaluate(name)
            click.echo(f"\n{'=' * 50}")
            click.echo(f"  {name}")
            click.echo(f"{'=' * 50}")
            click.echo(f"  Accuracy:        {m['accuracy']:.4f}")
            click.echo(f"  Precision (macro): {m['precision_macro']:.4f}")
            click.echo(f"  Recall (macro):    {m['recall_macro']:.4f}")
            click.echo(f"  F1 (macro):        {m['f1_macro']:.4f}")
            if "roc_auc_macro" in m:
                click.echo(f"  ROC-AUC (macro):   {m['roc_auc_macro']:.4f}")
            if "cross_validation" in m:
                cv = m["cross_validation"]
                click.echo(f"  Cross-Val ({cv['n_folds']}-fold): {cv['mean']:.4f} +/- {cv['std']:.4f}")
        except FileNotFoundError:
            click.echo(f"  {name}: no saved model found — run 'train --model {name}' first.", err=True)

    click.echo(f"\nMetrics saved to outputs/reports/")


@main.command()
@click.option("--model", required=True, help="Model name to use for prediction.")
@click.option("--input", "input_path", required=True, help="Path to CSV file with new transactions.")
@click.option("--output", "output_path", default=None, help="Output CSV path (default: stdout).")
@click.pass_context
def predict(ctx: click.Context, model: str, input_path: str, output_path: str | None) -> None:
    """Predict risk levels for new transactions."""
    _validate_model_name(model)
    pipe = _make_pipeline(ctx)
    pipe.prepare_data()

    click.echo(f"Predicting with {model}...")
    result = pipe.predict(model, input_path)

    if output_path:
        result.to_csv(output_path, index=False)
        click.echo(f"Predictions saved to {output_path}")
    else:
        click.echo(result[["predicted_risk", "prob_low_risk", "prob_moderate_risk", "prob_high_risk"]].to_string())


@main.command()
@click.option("--type", "viz_type", default="all", help="Plot type: all, distributions, tuning, evaluation, features.")
@click.option("--model", default=None, help="If set, only train/evaluate this model for plots. Default: all.")
@click.pass_context
def visualize(ctx: click.Context, viz_type: str, model: str | None) -> None:
    """Generate visualizations."""
    if viz_type not in VALID_VIZ_TYPES:
        click.echo(f"Invalid type '{viz_type}'. Choose from: {', '.join(VALID_VIZ_TYPES)}", err=True)
        sys.exit(1)

    pipe = _make_pipeline(ctx)
    pipe.prepare_data()

    # We need trained + evaluated models for most plots
    needs_training = viz_type in ("all", "tuning", "evaluation", "features")
    if needs_training:
        if model:
            _validate_model_name(model)
            pipe.train(model)
            pipe.evaluate(model)
        else:
            pipe.train_all()
            pipe.evaluate_all()

    if viz_type == "all":
        pipe.visualize_all()
    elif viz_type == "distributions":
        pipe.visualize_distributions()
    elif viz_type == "tuning":
        pipe.visualize_tuning()
    elif viz_type == "evaluation":
        pipe.visualize_evaluation()
    elif viz_type == "features":
        pipe.visualize_features()

    click.echo(f"Plots saved to {pipe.config['outputs']['figures_dir']}/")


def _make_pipeline(ctx: click.Context) -> Pipeline:
    return Pipeline(ctx.obj["config"])


def _validate_model_name(name: str) -> None:
    available = registry.list_models()
    if name not in available:
        click.echo(f"Unknown model '{name}'. Available: {', '.join(available)}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
