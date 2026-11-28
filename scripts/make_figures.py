"""Figures for chapter 4 of the thesis, built only from results/*.json (re-run after any experiment is re-run).

Usage (from backend/): uv run --group ml python scripts/make_figures.py [--out results/figures]
Writes <name>.png (300 dpi) and <name>.pdf for every figure and captions.md with suggested captions and sources.

Colour follows the entity in every figure (validated palette, light print surface):
  models:     classic / free flow = neutral grey, GBDT = blue, table = orange, GNN = aqua;
  algorithms: Dijkstra = neutral grey, A* = violet, ALT (service, free-flow landmarks) = green, ALT exact = magenta.
Every series also has its own marker and a direct label, so the figures survive greyscale printing.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="results/figures")
args = ap.parse_args()
R = Path(args.results)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df"
NEUTRAL, NEUTRAL_DARK = "#8a8985", "#52514e"
GBDT, TABLE, GNN = "#2a78d6", "#eb6834", "#1baf7a"
ASTAR, ALTFF, ALTEX = "#6250d6", "#008300", "#e87ba4"
W1, W2 = 6.3, 3.0  # inches: full text width of A4 with 2.5/1 cm margins, single-row height

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "lines.markersize": 5.5, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42,
})
captions: list[str] = []


def num(x, digits=3):
    """Ukrainian decimal comma, trimmed."""
    s = f"{x:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{x:.0f}"
    return s.replace(".", ",")


def comma_axis(ax, axis="y"):
    f = FuncFormatter(lambda v, _: num(v, 3) if v < 1 else (f"{v:,.0f}".replace(",", " ") if v >= 1000 else num(v, 2)))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def log_axis(ax, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_locator(LogLocator(base=10))
    a.set_minor_formatter(NullFormatter())
    comma_axis(ax, axis)


def panel(ax, letter):
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def save(fig, name, caption, source):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    captions.append(f"## {name}\n\n{caption}\n\nДжерело: `{source}`.\n")
    print("wrote", name)


def label_end(ax, x, y, text, color=INK2, dx=4, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=8, color=color)


# ---------------------------------------------------------------- fig 1: algorithms (E16)
def fig_algorithms():
    r = json.loads((R / "e16/bench_e16.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(W1, W2 + 1.0))
    specs = {
        "grid": [("dijkstra", "Дейкстра", NEUTRAL, "o", "-"), ("astar_euclid", "A* (евклід)", ASTAR, "s", "-"),
                 ("alt_exact", "ALT", ALTEX, "D", "-")],
        "mall": [("dijkstra", "Дейкстра", NEUTRAL, "o", "-"), ("astar_euclid", "A* (евклід)", ASTAR, "s", "-"),
                 ("alt_ff", "ALT, орієнтири на вільних часах", ALTFF, "^", "-"),
                 ("alt_exact", "ALT, орієнтири на поточних вагах", ALTEX, "D", "--")],
    }
    for ax, part, letter, xlabel in ((axes[0], "grid", "а)", "Вузлів у ґратці"), (axes[1], "mall", "б)", "Вузлів у графі ТРЦ (4 поверхи)")):
        rows = r[part]
        keys = sorted(rows, key=lambda k: rows[k]["nodes"])
        xs = np.array([rows[k]["nodes"] for k in keys])
        for m, lab, col, mk, ls in specs[part]:
            per = [np.array(rows[k]["per_graph"][m]["exp"]) for k in keys]
            y = np.array([p.mean() for p in per])
            lo, hi = y - np.array([p.min() for p in per]), np.array([p.max() for p in per]) - y
            ax.errorbar(xs, y, yerr=[lo, hi], color=col, marker=mk, ls=ls, capsize=2, elinewidth=0.8, label=lab,
                        markeredgecolor="white", markeredgewidth=0.6)
        log_axis(ax, "x")
        log_axis(ax, "y")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Розкрито вузлів на запит")
        panel(ax, letter)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
        if part == "mall":
            ax.set_xticks([500, 1000, 2000])
    fig.tight_layout()
    save(fig, "fig_4_2_algorithms",
         "Кількість розкритих вузлів на запит для класичних алгоритмів: а) ґратка з 10% пропущених ребер, вага = довжина; "
         "б) згенеровані ТРЦ на 4 поверхи, вага = час проходу в симуляторі о 19:00. Середнє за 5 графами на розмір "
         "(по 100 запитів), вуса: мінімум і максимум між графами. Усі методи дають оптимальну вартість (E16).",
         "results/e16/bench_e16.json")


# ---------------------------------------------------------------- fig 2: route sensitivity to weight error (E11)
def fig_sensitivity():
    r = json.loads((R / "bench_sensitivity.json").read_text())["models"]
    fig, ax = plt.subplots(figsize=(W1 * 0.75, W2 + 0.4))
    noise = sorted([k for k in r if k.startswith("noise_")], key=lambda k: float(k.split("_")[1]))
    xs = [r[k]["mean_abs_log"] for k in noise]
    ys = [r[k]["regret_pct"][0] for k in noise]
    ax.plot(xs, ys, color=NEUTRAL, ls="--", marker="o", ms=4, label="випадковий шум ваг")
    for k, x, y in zip(noise, xs, ys):
        label_end(ax, x, y, f"σ = {num(float(k.split('_')[1]), 2)}", MUTED, dx=5, dy=-7)
    pts = [("free_flow", "вільний потік (класичний)", NEUTRAL_DARK, "X"), ("table", "таблиця «тип × година»", TABLE, "s"),
           ("gbdt_sensors_10%", "GBDT, датчики 10%", GBDT, "o"), ("gbdt_events(known)", "GBDT, відомі події", GBDT, "D")]
    for k, lab, col, mk in pts:
        x, y = r[k]["mean_abs_log"], r[k]["regret_pct"][0]
        lo, hi = r[k]["regret_pct"][1], r[k]["regret_pct"][2]
        ax.plot([x, x], [max(lo, 1e-4), hi], color=col, lw=0.9)
        ax.plot([x], [y], marker=mk, color=col, ls="none", ms=7, markeredgecolor="white", markeredgewidth=0.6, label=lab)
    log_axis(ax, "x")
    log_axis(ax, "y")
    ax.set_xlabel("Похибка ваг: середнє |ln(оцінка / істина)|")
    ax.set_ylabel("Регрет маршруту, %")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_4_3_sensitivity",
         "Чутливість маршруту до похибки ваг у статичній моделі (E11): регрет проти безшумної істини залежно від "
         "середньої логарифмічної похибки ваг. Сіра лінія: істинні ваги з випадковим шумом різної сили; точки: моделі "
         "ваг, вертикальні відрізки: 95% ДІ бутстрепом за ТРЦ.", "results/bench_sensitivity.json")


# ---------------------------------------------------------------- fig 3: forecast horizon (E14)
def fig_horizon():
    r = json.loads((R / "e14/bench_e14.json").read_text())["test_seen"]
    hs = [0, 15, 30, 45]
    fig, axes = plt.subplots(1, 2, figsize=(W1, W2 + 1.3))
    series = [("table", "таблиця", TABLE, "s", "-"), ("persistence", "«як зараз»", NEUTRAL, "o", "--"),
              ("gbdt_lags", "GBDT з лагами", GBDT, "o", "-"), ("gnn_L6", "GNN, 6 шарів", GNN, "D", "-")]
    bounds = [("bound_frozen", "межа: ідеальний поточний стан", NEUTRAL_DARK, "v", ":"),
              ("bound_known", "межа: + відомі розпочаті події", NEUTRAL_DARK, "^", ":")]
    for ax, metric, letter, ylabel in ((axes[0], "hot_mae", "а)", "MAE на «гарячих» ребрах, с"),
                                       (axes[1], "regret_pct", "б)", "Регрет маршруту, %")):
        for k, lab, col, mk, ls in series + (bounds if metric == "regret_pct" else []):
            if metric == "regret_pct" and k == "persistence":
                continue
            y = np.array([r[str(h)][k][metric][0] for h in hs])
            lo = np.array([r[str(h)][k][metric][1] for h in hs])
            hi = np.array([r[str(h)][k][metric][2] for h in hs])
            xs = hs if metric == "hot_mae" else hs[1:]
            if metric == "regret_pct":
                y, lo, hi = y[1:], lo[1:], hi[1:]
            ax.plot(xs, y, color=col, marker=mk, ls=ls, label=lab, markeredgecolor="white", markeredgewidth=0.6)
            if k in ("gbdt_lags", "gnn_L6"):
                ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0)
        ax.set_xlabel("Горизонт прогнозу, хв")
        ax.set_ylabel(ylabel)
        ax.set_xticks(hs if metric == "hot_mae" else hs[1:])
        if metric == "regret_pct":
            log_axis(ax, "y")
        else:
            comma_axis(ax)
        panel(ax, letter)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    save(fig, "fig_4_7_horizon",
         "Прогноз стану наперед у динамічному симуляторі (E14, test_seen, нові ТРЦ, seed 3–7): а) MAE часу ребра на "
         "«гарячих» ребрах (сповільнення > 1,3×); б) регрет маршруту, логарифмічна шкала. Тінь: 95% ДІ бутстрепом за "
         "ТРЦ. Пунктир: недосяжні межі, обчислені прокруткою симулятора від істинного стану.",
         "results/e14/bench_e14.json")


# ---------------------------------------------------------------- fig 4: regret decomposition (E14, 30 min)
def fig_decomposition():
    r = json.loads((R / "e14/bench_e14.json").read_text())["test_seen"]["30"]
    gbdt, frozen, known = (r[k]["regret_pct"][0] for k in ("gbdt_lags", "bound_frozen", "bound_known"))
    parts = [(known, "нові події, що ще не почались", "#b9b8b2"),
             (frozen - known, "коли закінчаться розпочаті події", NEUTRAL),
             (gbdt - frozen, "залишок моделі", GBDT)]
    fig, ax = plt.subplots(figsize=(W1, 1.35))
    left = 0.0
    for v, lab, col in parts:
        ax.barh([0], [v], left=left, color=col, height=0.5, edgecolor="white", linewidth=2)
        share = 100 * v / gbdt
        ax.text(left + v / 2, 0.42, f"{lab}\n{num(v, 3)} п.п. ({share:.0f}%)", ha="center", va="bottom", fontsize=8,
                color=INK)
        left += v
    ax.set_xlim(0, gbdt * 1.02)
    ax.set_ylim(-0.4, 1.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    comma_axis(ax, "x")
    ax.set_xlabel(f"Регрет GBDT з лагами на 30 хв = {num(gbdt, 3)}%")
    fig.tight_layout()
    save(fig, "fig_4_8_regret_decomposition",
         "Розклад регрету GBDT з лагами на горизонті 30 хв (E14, test_seen): ~83% припадає на непередбачуваність подій "
         "(нові події та момент завершення вже розпочатих), лише ~17% можна було б прибрати кращою моделлю за наявних "
         "датчиків.", "results/e14/bench_e14.json")


# ---------------------------------------------------------------- fig 5: learned heuristic vs ALT (E09)
def fig_heuristic():
    r = json.loads((R / "bench_e09.json").read_text())["test_seen"]
    rows = [("dijkstra", "Дейкстра", NEUTRAL, "o"), ("euclid", "A* (евклід)", ASTAR, "s"),
            ("learned_cert", "Навчена евристика", GNN, "D"), ("hybrid_static", "Гібрид: ALT-вільний + навчена", GNN, "P"),
            ("alt_static", "ALT на вільних часах", ALTFF, "^"), ("hybrid_recompute", "Гібрид: ALT-перерахунок + навчена", GNN, "X"),
            ("alt_recompute", "ALT з перерахунком", ALTEX, "v")]
    q = 20
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.9), sharey=True)
    ys = np.arange(len(rows))[::-1]
    for y, (k, lab, col, mk) in zip(ys, rows):
        m, lo, hi = r[k]["expanded"]
        axes[0].errorbar([m], [y], xerr=[[m - lo], [hi - m]], color=col, marker=mk, capsize=2, elinewidth=0.9,
                         markeredgecolor="white", markeredgewidth=0.6)
        label_end(axes[0], hi, y, num(m, 0), INK2, dx=4)
        t = r[k]["setup_ms"] / q + r[k]["query_ms"]
        axes[1].plot([t], [y], color=col, marker=mk, markeredgecolor="white", markeredgewidth=0.6, ls="none")
        label_end(axes[1], t, y, num(t, 3), INK2, dx=5)
    axes[0].set_yticks(ys, [lab for _, lab, _, _ in rows])
    axes[0].set_xlabel("Розкрито вузлів\nна запит")
    axes[1].set_xlabel(f"Час на запит, мс\n(підготовка / {q} + пошук)")
    axes[0].set_xlim(0, 260)
    axes[1].set_xlim(0, 0.38)
    comma_axis(axes[1], "x")
    for ax, letter in zip(axes, ("а)", "б)")):
        ax.grid(axis="y", visible=False)
        panel(ax, letter)
    fig.tight_layout()
    save(fig, "fig_4_5_heuristic",
         "Навчена евристика A* проти класичних евристик на графах ТРЦ з натовпом (E09, test_seen): а) розкриті вузли, "
         "95% ДІ за ТРЦ; б) повний час на запит за 20 запитів на один знімок ваг. Усі методи оптимальні.",
         "results/bench_e09.json")


# ---------------------------------------------------------------- fig 6, 7: the service (E15)
def fig_service():
    r = json.loads((R / "e2e/bench_e2e.json").read_text())
    models = [("classic", "Класичний (вільний час)", NEUTRAL_DARK, "X"), ("table", "Таблиця «тип × година»", TABLE, "s"),
              ("gbdt", "GBDT з датчиками", GBDT, "o"), ("gnn", "GNN, 6 шарів", GNN, "D")]
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    ys = np.arange(len(models))[::-1]
    for sp, off, fill in (("seen", 0.14, True), ("unseen", -0.14, False)):
        for y, (k, lab, col, mk) in zip(ys, models):
            g = r["regret"][sp][k]
            m, lo, hi = 100 * g["mean"], 100 * g["lo"], 100 * g["hi"]
            ax.errorbar([m], [y + off], xerr=[[m - lo], [hi - m]], color=col, marker=mk, capsize=2, elinewidth=0.9,
                        markerfacecolor=col if fill else "white", markeredgecolor=col, ls="none")
            label_end(ax, hi, y + off, f"{num(m, 1 if m >= 1 else 3)}%", INK2, dx=4)
    ax.set_yticks(ys, [lab for _, lab, _, _ in models])
    log_axis(ax, "x")
    ax.set_xlim(5e-4, 150)
    ax.set_xlabel("Регрет маршруту, % (логарифмічна шкала)")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=INK2, marker="o", ls="none", label="знайомі типи подій"),
                       Line2D([], [], color=INK2, marker="o", markerfacecolor="white", ls="none", label="нові типи подій")],
              frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_4_9_service_regret",
         "Регрет маршруту, побудованого сервісом (E15): 6 тестових ТРЦ, яких моделі не бачили, по 7 920 запитів на "
         "спліт; 95% ДІ бутстрепом за групами «ТРЦ × день». Заповнені маркери: знайомі моделі типи подій, порожні: нові. "
         "Регрет класичного режиму на ~97% дають черги до ліфтів у моделі.", "results/e2e/bench_e2e.json")

    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for y, (k, lab, col, mk) in zip(ys, models):
        for kind, off, fill in (("cold", 0.14, True), ("warm", -0.14, False)):
            v = r["latency_ms"][k][kind]
            ax.plot([v["median"], v["p95"]], [y + off] * 2, color=col, lw=1.2)
            ax.plot([v["median"]], [y + off], marker=mk, color=col, markerfacecolor=col if fill else "white", ls="none")
            ax.plot([v["p95"]], [y + off], marker="|", color=col, ms=8, ls="none")
            label_end(ax, v["p95"], y + off, f"{num(v['median'], 2)} / {num(v['p95'], 2)}", INK2, dx=5)
    ax.set_yticks(ys, [lab for _, lab, _, _ in models])
    log_axis(ax, "x")
    ax.set_xlim(0.05, 40)
    ax.set_xlabel("Час відповіді сервісу, мс (маркер: медіана, риска: 95-й перцентиль)")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=INK2, marker="o", ls="none", label="з розрахунком ваг"),
                       Line2D([], [], color=INK2, marker="o", markerfacecolor="white", ls="none", label="ваги з кешу")],
              frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_4_10_service_latency",
         "Час відповіді сервісу на запит маршруту (E15, CPU, Python): з розрахунком ваг моделлю і з вагами з кешу "
         "5-хвилинного кроку. Підписи: медіана / 95-й перцентиль, мс.", "results/e2e/bench_e2e.json")


fig_algorithms()
fig_sensitivity()
fig_horizon()
fig_decomposition()
fig_heuristic()
fig_service()
demo = R / "e2e/demo_mall1649_day1_1910.png"
if demo.exists():
    captions.append("## demo_mall1649_day1_1910\n\nДвовимірна демонстрація сервісу: ТРЦ 1649, день 1, 19:10. Класичний "
                    "маршрут (пунктир) веде через ліфт із чергою (фактично 19 хв 17 с), маршрут з моделлю (суцільна лінія) "
                    "обходить його сходами (2 хв 48 с).\n\nДжерело: `results/e2e/demo_mall1649_day1_1910.png` (знімок `/demo`).\n")
(OUT / "captions.md").write_text("# Рисунки для розділу 4\n\nЗгенеровано `scripts/make_figures.py`.\n\n" + "\n".join(captions),
                                 encoding="utf-8")
