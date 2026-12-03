"""Efficiency strategies (spec §13): quantization, knowledge distillation, and Pareto plots."""

from gradeai.optimize.distill import distill_student, distillation_loss
from gradeai.optimize.pareto import compute_pareto_mask, plot_pareto
from gradeai.optimize.quantize import benchmark_quantization, quantize_dynamic_int8

__all__ = [
    "benchmark_quantization",
    "compute_pareto_mask",
    "distill_student",
    "distillation_loss",
    "plot_pareto",
    "quantize_dynamic_int8",
]
