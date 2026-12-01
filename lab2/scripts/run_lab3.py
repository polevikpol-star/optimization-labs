"""ЛР3: сравнение проекционных методов и исходная двумерная демонстрация."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys

import matplotlib
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from methods.projected_gd import ProjectedGradientDescent
from oracles.constrained_markowitz import ConstrainedMarkowitzOracle


RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = {
    "pgd": ("PGD", "#23588e"),
    "classic": ("Classic Polyak", "#ac431d"),
    "level": ("Level Polyak", "#167b64"),
}


def demo_2d(plt):
    oracle = ConstrainedMarkowitzOracle(dim=2, n_periods=300, seed=10, lam=1.0, w_max=1.0)

    w0 = np.array([0.5, 0.5])

    pgd = ProjectedGradientDescent(oracle=oracle, tol=1e-8)

    print("--- ЗАПУСК PROJECTED GRADIENT DESCENT ---")
    w_gd, history_w, history_dist = pgd.optimize(w0)
    print(f"Итоговые веса: w1={w_gd[0]:.4f}, w2={w_gd[1]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # График 1: Проверка сходимости
    axes[0].plot(history_dist, linewidth=2, color='purple')
    axes[0].set_yscale('log')
    axes[0].set_title('Сходимость Projected GD (Норма изменения весов)', fontsize=14)
    axes[0].set_xlabel('Итерация')
    axes[0].set_ylabel('Ошибка ||w_k - w_{k-1}||')
    axes[0].grid(True, which="both", ls="--")

    # График 2: Траектория на бюджетном симплексе.
    x = np.linspace(-0.2, 1.2, 100)
    y = np.linspace(-0.2, 1.2, 100)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i,j] = oracle.f(np.array([X[i,j], Y[i,j]]))

    # Линии уровня
    axes[1].contour(X, Y, Z, levels=20, cmap='viridis', alpha=0.6)
    # Допустимая область (где сумма = 1 и веса >= 0)
    axes[1].plot([0, 1], [1, 0], 'k--', label='Бюджет: w1+w2=1', linewidth=2)

    # Рисуем траекторию
    history_w = np.array(history_w)
    axes[1].plot(history_w[:, 0], history_w[:, 1], 'ro-', markersize=4, label='Траектория PGD')

    axes[1].set_title('Визуализация проекции в допустимую область', fontsize=14)
    axes[1].set_xlabel('Вес w1')
    axes[1].set_ylabel('Вес w2')
    axes[1].legend()
    axes[1].set_xlim(-0.1, 1.1)
    axes[1].set_ylim(-0.1, 1.1)
    fig.tight_layout()
    plt.show()


def plot_trajectories(plt, histories, output, tolerance):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    floor = 1e-18
    for method, history in histories.items():
        name, color = METHODS[method]
        iteration, elapsed, norm, gap = np.array(history).T
        for axis, x, y in zip(axes, (iteration, iteration, 1000 * elapsed),
                             (norm, np.abs(gap), norm)):
            axis.plot(x, np.maximum(y, floor), color=color, label=name, linewidth=1.8)
            axis.scatter(x[-1], max(y[-1], floor), color=color, s=22, zorder=3)
    last_iteration = max(history[-1][0] for history in histories.values())
    last_ms = 1000 * max(history[-1][1] for history in histories.values())
    for axis, title, xlabel, ylabel, xmax in zip(
        axes,
        ("Градиентное отображение", "Отклонение цели", "Сходимость по времени"),
        ("Итерация", "Итерация", "Время, мс"),
        (r"$\|G_L(w_k)\|_2$", r"$|f(w_k)-f_{\rm ref}|$", r"$\|G_L(w_k)\|_2$"),
        (last_iteration, last_iteration, last_ms),
    ):
        axis.set_xscale("symlog", linthresh=1)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel, yscale="log",
                 xlim=(0, max(1, xmax * 1.5)))
        axis.grid(alpha=0.25, which="major")
    for axis in (axes[0], axes[2]):
        axis.axhline(tolerance, color="#525c66", linestyle=":", linewidth=1.2,
                     label=r"Порог $10^{-8}$")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Одна стартовая точка · n=50 · seed=0 · λ=1 · активная доходность")
    fig.savefig(output / "convergence.png", dpi=170)
    plt.close(fig)


def plot_robustness(plt, source, output):
    with source.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    groups = {method: [r for r in rows if r["strategy"] == method
                       and r["status"] not in ("skipped_case", "not_selected")]
              for method in METHODS}
    if not all(groups.values()):
        raise ValueError(f"В CSV нет запусков для всех трёх методов: {source}")
    cases = [{(r["dim"], r["seed"], r["lam"], r["strict"]) for r in group}
             for group in groups.values()]
    if any(case_set != cases[0] for case_set in cases[1:]):
        raise ValueError("Для сравнения нужна общая сетка. Используйте --full-classic.")

    names, colors = zip(*METHODS.values())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for axis, field, title in zip(
        axes.flat,
        ("iterations", "gradient_evaluations", "capped_simplex_calls"),
        ("Итерации", "Вычисления градиента", "Внутренние проекции на симплекс"),
    ):
        values = [median(int(r[field]) for r in group if r[field]) for group in groups.values()]
        bars = axis.bar(names, values, color=colors)
        axis.set(title=f"{title} · медиана", yscale="log")
        axis.set_ylim(min(values) / 2, max(values) * 2.5)
        axis.bar_label(bars, labels=[f"{v:g}" for v in values], padding=3)

    axis = axes[1, 1]
    converged = [sum(r["status"] == "converged" for r in group) for group in groups.values()]
    totals = [len(group) for group in groups.values()]
    bars = axis.bar(names, [n / total for n, total in zip(converged, totals)], color=colors)
    axis.set(title="Доля успешных запусков", ylim=(0, 1.16))
    axis.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    axis.bar_label(bars, labels=[f"{n}/{total}" for n, total in zip(converged, totals)], padding=3)
    for axis in axes.flat:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Устойчивость и вычислительная стоимость · данные массового эксперимента")
    fig.savefig(output / "robustness.png", dpi=170)
    plt.close(fig)
    return dict(zip(METHODS, zip(converged, totals)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="показать исходный двумерный опыт")
    parser.add_argument("--output", type=Path, default=RESULTS / "lab3_polyak")
    args = parser.parse_args()
    if not args.demo:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.demo:
        demo_2d(plt)
        return

    from scripts.compare_polyak import MAX_ITER, TOL, active_return_case, projected_polyak

    args.output.mkdir(parents=True, exist_ok=True)
    counts = plot_robustness(plt, RESULTS / "polyak_robustness.csv", args.output)
    oracle, w0, w_star, _, _ = active_return_case()
    f_star = oracle.f(w_star)
    histories = {}
    print(f"ЛР3: dim={oracle.dim}, seed=0, λ={oracle.lam:g}, TOL={TOL:g}, MAX_ITER={MAX_ITER}")
    for method, (name, _) in METHODS.items():
        history = []
        result = projected_polyak(oracle, w0, f_star, method,
                                  observe=lambda *sample: history.append(sample))
        if not history:
            raise RuntimeError(f"{name}: {result['error']}")
        histories[method] = history
        print(f"{name}: {result['status']}, {result['iterations']} ит., "
              f"||G||={result['pg_norm']}, {1000 * history[-1][1]:.2f} мс, "
              f"массовый прогон {counts[method][0]}/{counts[method][1]}", flush=True)
        if result["error"]:
            print(f"  {result['error']}", flush=True)

    plot_trajectories(plt, histories, args.output, TOL)
    with (args.output / "trajectories.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("strategy", "iteration", "time_seconds", "pg_norm", "gap"))
        for method, history in histories.items():
            writer.writerows((method, *sample) for sample in history)
    print("Результаты:", args.output)


if __name__ == "__main__":
    main()
