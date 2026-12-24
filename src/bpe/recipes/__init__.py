"""End-to-end business prediction recipes and registry metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class RecipeSpec:
    """Declarative metadata describing a runnable business recipe."""

    name: str
    module: str
    entrypoint: str
    category: str
    description: str
    required_inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]


RECIPE_CATALOG: Dict[str, RecipeSpec] = {
    "demand_forecast": RecipeSpec(
        name="demand_forecast",
        module="bpe.recipes.demand_forecast",
        entrypoint="run_demand_forecast_recipe",
        category="forecasting",
        description="Seasonal Holt-Winters-style demand forecasting with safety buffers.",
        required_inputs=("history", "horizon", "season_length"),
        outputs=("point_forecast", "lower_bound", "upper_bound", "metrics"),
    ),
    "revenue_projection": RecipeSpec(
        name="revenue_projection",
        module="bpe.recipes.revenue_projection",
        entrypoint="run_revenue_projection_recipe",
        category="finance",
        description="Cohort-based ARR/MRR projection with scenario sensitivity bands.",
        required_inputs=("starting_mrr", "monthly_new_mrr", "churn_rate", "months"),
        outputs=("scenarios", "base_ending_arr", "net_revenue_retention"),
    ),
    "churn_playbook": RecipeSpec(
        name="churn_playbook",
        module="bpe.recipes.churn_playbook",
        entrypoint="run_churn_playbook_recipe",
        category="retention",
        description="Scores accounts, segments risk tiers, and assigns retention actions.",
        required_inputs=("accounts", "intervention_budget"),
        outputs=("actions", "expected_saved_arr", "budget_used"),
    ),
    "pricing_experiment": RecipeSpec(
        name="pricing_experiment",
        module="bpe.recipes.pricing_experiment",
        entrypoint="run_pricing_experiment_recipe",
        category="experimentation",
        description="Elasticity estimation and revenue-optimal price test design.",
        required_inputs=("price_points", "demand_obs", "unit_cost"),
        outputs=("elasticity", "recommended_price", "sample_size_per_arm"),
    ),
    "inventory_replenish": RecipeSpec(
        name="inventory_replenish",
        module="bpe.recipes.inventory_replenish",
        entrypoint="run_inventory_replenish_recipe",
        category="operations",
        description="EOQ, safety stock, and reorder point calculation per SKU.",
        required_inputs=("skus",),
        outputs=("orders", "total_order_cost", "stockout_risk_skus"),
    ),
    "marketing_mix": RecipeSpec(
        name="marketing_mix",
        module="bpe.recipes.marketing_mix",
        entrypoint="run_marketing_mix_recipe",
        category="marketing",
        description="Adstock and Hill-saturation channel attribution with budget reallocation.",
        required_inputs=("channels", "total_budget"),
        outputs=("attributions", "recommended_allocation", "projected_lift"),
    ),
    "drift_monitor_job": RecipeSpec(
        name="drift_monitor_job",
        module="bpe.recipes.drift_monitor_job",
        entrypoint="run_drift_monitor_recipe",
        category="mlops",
        description="Scheduled PSI/mean-shift drift monitor returning alert severities.",
        required_inputs=("reference", "current"),
        outputs=("alerts", "overall_status", "retrain_recommended"),
    ),
    "model_promotion": RecipeSpec(
        name="model_promotion",
        module="bpe.recipes.model_promotion",
        entrypoint="run_model_promotion_recipe",
        category="mlops",
        description="Evaluates champion-challenger promotion gates across metrics and SLA.",
        required_inputs=("champion", "challenger", "policy"),
        outputs=("decision", "gate_results", "rollback_plan"),
    ),
    "executive_digest": RecipeSpec(
        name="executive_digest",
        module="bpe.recipes.executive_digest",
        entrypoint="run_executive_digest_recipe",
        category="reporting",
        description="Compiles KPI deltas, risks, and action items into an executive digest.",
        required_inputs=("kpis", "highlights", "risks"),
        outputs=("headline", "kpi_summary", "action_items"),
    ),
}


def list_recipes(category: Optional[str] = None) -> List[RecipeSpec]:
    """Return registered recipe specs, optionally filtered by category."""
    specs = [RECIPE_CATALOG[k] for k in sorted(RECIPE_CATALOG)]
    if category is None:
        return specs
    target = category.strip().lower()
    return [spec for spec in specs if spec.category.lower() == target]


def get_recipe_spec(name: str) -> RecipeSpec:
    """Look up a recipe specification by name."""
    if name not in RECIPE_CATALOG:
        available = ", ".join(sorted(RECIPE_CATALOG))
        raise KeyError(f"Unknown recipe '{name}'. Available: {available}")
    return RECIPE_CATALOG[name]


def validate_recipe_inputs(name: str, payload: Dict[str, object]) -> List[str]:
    """Return missing required input keys for the specified recipe."""
    spec = get_recipe_spec(name)
    return [key for key in spec.required_inputs if key not in payload]


__all__ = [
    "RECIPE_CATALOG",
    "RecipeSpec",
    "get_recipe_spec",
    "list_recipes",
    "validate_recipe_inputs",
]
