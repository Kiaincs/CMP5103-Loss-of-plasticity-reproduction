"""Makes every figure and every number on the report page.

Run from the main folder of the repository:
    python src/make_figures.py
It reads results/*.csv and writes docs/static/images/*.png, docs/static/js/digit.js
and results/summary.csv
"""
import csv, json, os, statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

IMAGES = "docs/static/images"
SCRIPTS = "docs/static/js"
ORANGE, BLUE, GREY = "#c8500a", "#1b6ca8", "#8a8f98"
NAMES = {"backprop": "Normal backprop", "cbp": "Continual backprop"}
COLORS = {"backprop": ORANGE, "cbp": BLUE}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e8eb", "axes.axisbelow": True,
                     "savefig.dpi": 160, "savefig.bbox": "tight"})


def save(name):
    plt.savefig(f"{IMAGES}/{name}.png")
    plt.close()


def read(name, column="accuracy"):
    """Returns one list of values per seed (only the seeds that have a result file)."""
    runs = []
    for seed in [0, 1, 2]:
        if not os.path.exists(f"results/{name}_seed{seed}.csv"):
            continue
        with open(f"results/{name}_seed{seed}.csv") as file:
            runs.append([float(row[column]) for row in csv.DictReader(file)])
    return runs


def spread_of(values):
    """Standard deviation, or 0 if there is only one seed."""
    return statistics.stdev(values) if len(values) > 1 else 0.0


def bins(run, size):
    return [statistics.mean(run[i:i + size]) for i in range(0, len(run), size)]


def draw(ax, runs, color, label, size=5):
    """Mean line over seeds, with a band of one standard deviation."""
    binned = [bins(run, size) for run in runs]
    middle = [statistics.mean(v) for v in zip(*binned)]
    spread = [spread_of(v) for v in zip(*binned)]
    tasks = [i * size + size / 2 for i in range(len(middle))]
    ax.plot(tasks, middle, color=color, lw=2.2, label=label)
    ax.fill_between(tasks, [m - s for m, s in zip(middle, spread)],
                    [m + s for m, s in zip(middle, spread)], color=color, alpha=0.2, lw=0)


# ---------- Diagrams for the method section ----------

def circle(ax, x, y, text="", face="white", edge="#333333", r=0.28):
    ax.add_patch(plt.Circle((x, y), r, facecolor=face, edgecolor=edge, lw=1.6, zorder=3))
    ax.text(x, y, text, ha="center", va="center", zorder=4, fontsize=11)


def blank(width, height, xlim, ylim, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(width, height))
    for ax in ([axes] if panels == 1 else axes):
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off")
    return fig, axes


def figure_tasks():
    from torchvision import datasets
    import torch
    data = datasets.MNIST("data", train=True, download=True)
    picture = data.data[0].reshape(784)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
    for ax, fraction in zip(axes, [0, 0.1, 0.5, 1.0]):
        rng = torch.Generator().manual_seed(1)
        order = torch.arange(784)
        k = int(784 * fraction)
        chosen = torch.randperm(784, generator=rng)[:k]
        order[chosen] = chosen[torch.randperm(k, generator=rng)]
        ax.imshow(picture[order].reshape(28, 28), cmap="gray")
        ax.set_title("Original" if k == 0 else f"{int(fraction * 100)}% shuffled")
        ax.axis("off")
    save("tasks")
    # The same picture for the interactive figure on the page
    os.makedirs("docs/static/js", exist_ok=True)
    with open("docs/static/js/digit.js", "w") as file:
        file.write("const DIGIT = " + str(picture.tolist()).replace(" ", "") + ";\n")


def figure_dead_unit():
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot([-3, 0, 3], [0, 0, 3], color=BLUE, lw=3)
    ax.axvspan(-3, 0, color=ORANGE, alpha=0.12, lw=0)
    ax.plot([-1.5], [0], "o", ms=11, color=ORANGE, zorder=5)
    ax.plot([1.5], [1.5], "o", ms=11, color=BLUE, zorder=5)
    ax.annotate("stuck: output 0, slope 0,\nso no weight update", (-1.5, 0.08), (-2.85, 1.35),
                arrowprops=dict(arrowstyle="->", color=ORANGE), color=ORANGE)
    ax.annotate("alive: slope 1,\nso it can learn", (1.5, 1.45), (1.75, 0.45),
                arrowprops=dict(arrowstyle="->", color=BLUE), color=BLUE)
    ax.set_xlabel("input to the unit"); ax.set_ylabel("output (ReLU)")
    save("dead_unit")


def figure_score():
    units = [("A", 2.0, [0.5, -1.0, 0.3]), ("B", 0.0, [0.9, -0.7, 0.8]), ("C", 0.4, [0.2, -0.1, 0.1])]
    fig, axes = blank(11, 3.6, (-0.6, 3.4), (-1.75, 1.7), 3)
    for ax, (name, output, weights) in zip(axes, units):
        score = abs(output) * sum(abs(w) for w in weights)
        lowest = name == "B"
        color = ORANGE if lowest else BLUE
        for y, w in zip([1.1, 0, -1.1], weights):
            ax.plot([0, 2.6], [0, y], color=color, lw=0.8 + 3 * abs(w), alpha=0.7, zorder=1)
            ax.text(1.5, y * 0.58 + 0.16, f"{w:g}", fontsize=11, ha="center",
                    bbox=dict(fc="white", ec="none", pad=0.8), zorder=2)
            circle(ax, 2.6, y, r=0.2)
        circle(ax, 0, 0, f"{output:g}", face="#fbe6d8" if lowest else "#dcebf7", edge=color, r=0.36)
        ax.set_title(f"Unit {name}: score = {score:.2f}" + ("  (lowest)" if lowest else ""), color=color)
    save("score")


def figure_replace():
    fig, axes = blank(11, 4.1, (-0.5, 4.5), (-1.9, 1.95), 3)
    titles = ["1. Find the least useful unit", "2. Reset it", "3. Let it learn again"]
    notes = ["lowest score", "new random weights in,\nzero weights out", "outgoing weights\ngrow from zero"]
    for step, ax in enumerate(axes):
        for y in [1.1, 0, -1.1]:
            for z in [1.1, 0, -1.1]:
                weak = z == -1.1
                color = [ORANGE, "#2b8a3e", "#2b8a3e"][step] if weak else "#b9bec6"
                ax.plot([0, 2], [y, z], color=color, lw=2 if weak else 1, zorder=1)
                weak = y == -1.1
                color = [ORANGE, "#2b8a3e", "#2b8a3e"][step] if weak else "#b9bec6"
                style = ":" if weak and step == 1 else "-"
                ax.plot([2, 4], [y, z], color=color, lw=[1, 1.4, 1.4][step] if weak else 1, ls=style, zorder=1)
        for y in [1.1, 0, -1.1]:
            circle(ax, 0, y); circle(ax, 4, y)
            weak = y == -1.1
            circle(ax, 2, y, face=["#fbe6d8", "#ddf2e1", "#ddf2e1"][step] if weak else "white",
                   edge=[ORANGE, "#2b8a3e", "#2b8a3e"][step] if weak else "#333333")
        ax.set_title(titles[step], fontsize=12.5)
        ax.text(2, -1.52, notes[step], ha="center", va="top", fontsize=10.5)
    save("replace")


def figure_counter():
    fig, ax = plt.subplots(figsize=(7.5, 3))
    count, values = 0.0, []
    for step in range(420):
        count += (100 if step > 100 else 0) * 1e-4
        values.append(count)
        if count >= 1:
            count -= 1
    ax.plot(values, color=BLUE, lw=2)
    ax.axhline(1, color=ORANGE, ls="--", lw=1.5)
    ax.text(4, 1.04, "one unit is replaced each time the counter reaches 1", color=ORANGE, fontsize=11)
    ax.axvspan(0, 100, color=GREY, alpha=0.15, lw=0)
    ax.text(50, 0.45, "all units\nstill protected", ha="center", color="#555b63", fontsize=11)
    ax.set_ylim(0, 1.2); ax.set_xlabel("pictures seen"); ax.set_ylabel("replacement counter")
    save("counter")


# ---------- Results ----------

def data_for_result_chart():
    """Mean and standard deviation per 5 tasks, for the interactive result chart."""
    result = {}
    for percent in [10, 50, 100]:
        for method in ["backprop", "cbp"]:
            binned = [bins(run, 5) for run in read(f"{method}_{percent}")]
            result[f"{method}_{percent}"] = {
                "mean": [round(statistics.mean(v), 2) for v in zip(*binned)],
                "sd": [round(spread_of(v), 2) for v in zip(*binned)]}
    with open(f"{SCRIPTS}/results_data.js", "w") as file:
        file.write("const RESULTS = " + json.dumps(result) + ";\n")

def figure_main():
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for method in ["backprop", "cbp"]:
        draw(ax, read(f"{method}_100"), COLORS[method], NAMES[method])
    ax.set_xlabel("Task number"); ax.set_ylabel("Online accuracy (%)")
    ax.legend(frameon=False, loc="lower left")
    save("main_result")


def figure_extension():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), sharey=True)
    for ax, percent in zip(axes, [10, 50, 100]):
        for method in ["backprop", "cbp"]:
            draw(ax, read(f"{method}_{percent}"), COLORS[method], NAMES[method])
        ax.set_title(f"{percent}% of pixels shuffled"); ax.set_xlabel("Task number")
    axes[0].set_ylabel("Online accuracy (%)")
    axes[0].legend(frameon=False, loc="lower right")
    save("extension")


def figure_diagnostics():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    columns = [("dead_percent", "Dead units (%)"), ("weight_size", "Average weight size"),
               ("effective_rank", "Effective rank")]
    for ax, (column, title) in zip(axes, columns):
        for method in ["backprop", "cbp"]:
            draw(ax, read(f"diagnostics_{method}", column), COLORS[method], NAMES[method])
        ax.set_title(title); ax.set_xlabel("Task number"); ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper left")
    save("diagnostics")


def write_summary():
    """First 10 tasks against last 10 tasks, mean and standard deviation over 3 seeds."""
    rows = []
    def add(measure, setting, method, runs):
        first = [statistics.mean(run[:10]) for run in runs]
        last = [statistics.mean(run[-10:]) for run in runs]
        change = [b - a for a, b in zip(first, last)]
        row = [measure, setting, method]
        for values in [first, last, change]:
            row += [round(statistics.mean(values), 4), round(spread_of(values), 4)]
        rows.append(row)
    for percent in [100, 50, 10]:
        for method in ["backprop", "cbp"]:
            add("accuracy", f"{percent}% shuffled", method, read(f"{method}_{percent}"))
    if os.path.exists("results/diagnostics_cbp_seed0.csv"):
        for column in ["dead_percent", "weight_size", "effective_rank"]:
            for method in ["backprop", "cbp"]:
                add(column, "100% shuffled", method, read(f"diagnostics_{method}", column))
    with open("results/summary.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["measure", "setting", "method", "first10_mean", "first10_sd",
                         "last10_mean", "last10_sd", "change_mean", "change_sd"])
        writer.writerows(rows)
    for row in rows:
        print(*row)


if __name__ == "__main__":
    os.makedirs(IMAGES, exist_ok=True)
    figure_tasks(); figure_dead_unit(); figure_score(); figure_replace(); figure_counter()
    if "diagrams" not in sys.argv:
        figure_main(); figure_extension(); data_for_result_chart(); write_summary()
        if os.path.exists("results/diagnostics_cbp_seed0.csv"):
            figure_diagnostics()
