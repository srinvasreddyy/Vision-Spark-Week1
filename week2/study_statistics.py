"""Study-time statistics mini-lab; uses only the Python standard library."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import median


STUDY_HOURS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
QUIZ_MARKS = [42, 48, 55, 62, 68, 74, 81, 88]
DOT_VECTOR_A = [1, 2, 3]
DOT_VECTOR_B = [4, 5, 6]
LEARNING_RATES = (0.01, 0.1)
ITERATIONS = 200
OUTPUT_DIR = Path(__file__).resolve().parent


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean requires at least one value")
    return sum(values) / len(values)


def variance(values: list[float], *, sample: bool = False) -> float:
    denominator = len(values) - 1 if sample else len(values)
    if denominator <= 0:
        raise ValueError("variance requires at least two values for the sample convention")
    center = mean(values)
    return sum((value - center) ** 2 for value in values) / denominator


def covariance(left: list[float], right: list[float], *, sample: bool = False) -> float:
    if len(left) != len(right):
        raise ValueError("paired lists must have equal length")
    denominator = len(left) - 1 if sample else len(left)
    if denominator <= 0:
        raise ValueError("covariance requires at least two paired values")
    left_mean = mean(left)
    right_mean = mean(right)
    return sum(
        (x - left_mean) * (y - right_mean) for x, y in zip(left, right)
    ) / denominator


def correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right):
        raise ValueError("paired lists must have equal length")
    if len(left) < 2:
        raise ValueError("correlation requires at least two paired values")
    left_sd = math.sqrt(variance(left, sample=True))
    right_sd = math.sqrt(variance(right, sample=True))
    if left_sd == 0 or right_sd == 0:
        return None
    return covariance(left, right, sample=True) / (left_sd * right_sd)


def fit_gradient_descent(
    x_values: list[float], y_values: list[float], rate: float, iterations: int
) -> list[float]:
    """Fit y = intercept + slope*x after standardizing both input columns."""
    x_mean = mean(x_values)
    y_mean = mean(y_values)
    x_sd = math.sqrt(variance(x_values))
    y_sd = math.sqrt(variance(y_values))
    x_scaled = [(value - x_mean) / x_sd for value in x_values]
    y_scaled = [(value - y_mean) / y_sd for value in y_values]
    intercept = 0.0
    slope = 0.0
    losses = []

    for _ in range(iterations + 1):
        residuals = [
            intercept + slope * x - y
            for x, y in zip(x_scaled, y_scaled)
        ]
        losses.append(sum(error * error for error in residuals) / len(residuals))
        if len(losses) > iterations:
            break
        intercept_gradient = 2 * sum(residuals) / len(residuals)
        slope_gradient = (
            2 * sum(error * x for error, x in zip(residuals, x_scaled))
            / len(residuals)
        )
        intercept -= rate * intercept_gradient
        slope -= rate * slope_gradient
    return losses


def make_loss_svg(losses_by_rate: dict[float, list[float]]) -> str:
    width, height = 800, 480
    left, right, top, bottom = 78, 28, 54, 72
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_iteration = max(len(losses) - 1 for losses in losses_by_rate.values())
    max_loss = max(losses[0] for losses in losses_by_rate.values())
    colors = {0.01: "#2563eb", 0.1: "#dc2626"}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="400" y="28" text-anchor="middle" font-family="sans-serif" font-size="20">Gradient descent: loss by iteration</text>',
    ]

    for index in range(6):
        y_value = max_loss * index / 5
        y = top + plot_height * (1 - index / 5)
        elements.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#e5e7eb"/>'
        )
        elements.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{y_value:.2f}</text>'
        )

    elements.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#374151"/>',
            f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#374151"/>',
            f'<text x="{left + plot_width / 2}" y="{height - 20}" text-anchor="middle" font-family="sans-serif" font-size="14">Iteration</text>',
            f'<text x="20" y="{top + plot_height / 2}" transform="rotate(-90 20 {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="14">Mean squared error</text>',
        ]
    )

    for rate, losses in losses_by_rate.items():
        points = []
        for iteration, loss in enumerate(losses):
            x = left + plot_width * iteration / max_iteration
            y = top + plot_height * (1 - loss / max_loss)
            points.append(f"{x:.2f},{y:.2f}")
        elements.append(
            f'<polyline fill="none" stroke="{colors[rate]}" stroke-width="2.5" points="{" ".join(points)}"/>'
        )
        legend_y = top + 20 + 24 * list(losses_by_rate).index(rate)
        elements.extend(
            [
                f'<line x1="{width - 175}" y1="{legend_y}" x2="{width - 150}" y2="{legend_y}" stroke="{colors[rate]}" stroke-width="3"/>',
                f'<text x="{width - 142}" y="{legend_y + 4}" font-family="sans-serif" font-size="13">rate = {rate}</text>',
            ]
        )

    elements.append("</svg>")
    return "\n".join(elements) + "\n"


def build_report() -> tuple[str, dict[float, list[float]]]:
    hours_mean = mean(STUDY_HOURS)
    hours_median = median(STUDY_HOURS)
    hours_pop_var = variance(STUDY_HOURS)
    hours_sample_var = variance(STUDY_HOURS, sample=True)
    marks_mean = mean(QUIZ_MARKS)
    marks_median = median(QUIZ_MARKS)
    paired_cov_pop = covariance(STUDY_HOURS, QUIZ_MARKS)
    paired_cov_sample = covariance(STUDY_HOURS, QUIZ_MARKS, sample=True)
    paired_corr = correlation(STUDY_HOURS, QUIZ_MARKS)

    outlier_hours = STUDY_HOURS[:-1] + [25.0]
    outlier_summary = (
        mean(outlier_hours),
        median(outlier_hours),
        variance(outlier_hours),
    )
    constant = [5.0] * 8
    constant_corr = correlation(constant, QUIZ_MARKS)
    vector_dot = sum(a * b for a, b in zip(DOT_VECTOR_A, DOT_VECTOR_B))
    losses_by_rate = {
        rate: fit_gradient_descent(STUDY_HOURS, QUIZ_MARKS, rate, ITERATIONS)
        for rate in LEARNING_RATES
    }

    lines = [
        "Week 2 — Study-time Statistics",
        "Input study_hours: " + repr(STUDY_HOURS),
        "Input quiz_marks:  " + repr(QUIZ_MARKS),
        "",
        "Study hours:",
        f"  mean = {hours_mean:.4f}",
        f"  median = {hours_median:.4f}",
        f"  population variance (divide by n) = {hours_pop_var:.4f}",
        f"  sample variance (divide by n-1) = {hours_sample_var:.4f}",
        f"  population standard deviation = {math.sqrt(hours_pop_var):.4f}",
        f"  sample standard deviation = {math.sqrt(hours_sample_var):.4f}",
        "",
        "Quiz marks:",
        f"  mean = {marks_mean:.4f}",
        f"  median = {marks_median:.4f}",
        "",
        "Paired observations:",
        f"  population covariance = {paired_cov_pop:.4f}",
        f"  sample covariance = {paired_cov_sample:.4f}",
        f"  Pearson correlation = {paired_corr:.4f}",
        f"  dot product {DOT_VECTOR_A} · {DOT_VECTOR_B} = {vector_dot}",
        "",
        "Outlier test (replace 5.0 study hours with 25.0):",
        f"  original mean / median / population variance = {hours_mean:.4f} / {hours_median:.4f} / {hours_pop_var:.4f}",
        f"  changed  mean / median / population variance = {outlier_summary[0]:.4f} / {outlier_summary[1]:.4f} / {outlier_summary[2]:.4f}",
        "",
        "Constant-vector test:",
        f"  correlation of {constant} with quiz marks = {'undefined (zero standard deviation)' if constant_corr is None else f'{constant_corr:.4f}'}",
        "",
        f"Gradient descent (standardized features and target; MSE; {ITERATIONS} iterations):",
    ]
    for rate, losses in losses_by_rate.items():
        lines.append(
            f"  rate {rate:.2f}: initial loss = {losses[0]:.6f}, "
            f"final loss = {losses[-1]:.6f}"
        )
    lines.append(
        "  lower final loss: "
        + f"{min(losses_by_rate, key=lambda rate: losses_by_rate[rate][-1]):.2f}"
    )
    lines.extend(
        [
            "",
            "Interpretation: The 25-hour outlier raises the mean and population variance",
            "substantially, while the median shifts less. The positive correlation is",
            "association in this synthetic sample, not evidence of causation.",
        ]
    )
    return "\n".join(lines) + "\n", losses_by_rate


def main() -> None:
    report, losses_by_rate = build_report()
    (OUTPUT_DIR / "output.txt").write_text(report, encoding="utf-8")
    (OUTPUT_DIR / "loss_comparison.svg").write_text(
        make_loss_svg(losses_by_rate), encoding="utf-8"
    )
    print(report, end="")
    print(f"\nGenerated {OUTPUT_DIR / 'output.txt'} and {OUTPUT_DIR / 'loss_comparison.svg'}")


if __name__ == "__main__":
    main()
