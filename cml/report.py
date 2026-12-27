"""SVG chart and Markdown report generation for Phase 5."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import html
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from cml.grid import GridMap, astar_shortest_path
from cml.logger import MISTAKE_OUTCOMES, StepRecord


def generate_bar_chart_svg(
    title: str,
    y_label: str,
    bars: List[Tuple[str, float, float, float, str]],
    out_path: str | Path,
) -> Path:
    """Generate a clean SVG bar chart with 95% CI error bars.

    Each item in `bars` is (label, mean, ci_low, ci_high, hex_color).
    """
    width, height = 560, 320
    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 60
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    max_val = max((ci_hi for _, _, _, ci_hi, _ in bars), default=1.0)
    max_val = max(max_val * 1.15, 1.0)

    def y_px(val: float) -> float:
        return pad_t + plot_h * (1.0 - val / max_val)

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold" fill="#1f2937">{title}</text>',
        f'<text x="18" y="{pad_t + plot_h / 2}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#4b5563" transform="rotate(-90 18 {pad_t + plot_h / 2})">{y_label}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#9ca3af" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#9ca3af" stroke-width="1.5"/>',
    ]

    # Gridlines
    for tick_i in range(5):
        v = max_val * tick_i / 4.0
        yp = y_px(v)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + plot_w}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#6b7280">{v:.1f}</text>')

    n_bars = max(1, len(bars))
    slot_w = plot_w / n_bars
    bar_w = min(70.0, slot_w * 0.55)

    for idx, (label, mean, lo, hi, color) in enumerate(bars):
        cx = pad_l + slot_w * (idx + 0.5)
        x0 = cx - bar_w / 2.0
        y_top = y_px(mean)
        y_bot = y_px(0.0)
        lines.append(
            f'<rect x="{x0:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{max(0.0, y_bot - y_top):.1f}" fill="{color}" rx="4"/>'
        )
        # Error bar
        y_lo = y_px(lo)
        y_hi = y_px(hi)
        lines.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="2"/>')
        lines.append(f'<line x1="{cx - 7:.1f}" y1="{y_hi:.1f}" x2="{cx + 7:.1f}" y2="{y_hi:.1f}" stroke="#111827" stroke-width="2"/>')
        lines.append(f'<line x1="{cx - 7:.1f}" y1="{y_lo:.1f}" x2="{cx + 7:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="2"/>')
        lines.append(f'<text x="{cx:.1f}" y="{y_hi - 6:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#111827">{mean:.1f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 22}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#1f2937">{label}</text>')

    lines.append("</svg>")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def write_experiment_report(
    results_by_size: Dict[int, Dict[str, object]],
    race_result: Dict[str, object],
    out_dir: str | Path,
) -> Path:
    """Write SVG charts and a comprehensive Markdown report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    colors = {
        "solo": "#64748b",
        "shared": "#2563eb",
        "shuffled": "#f59e0b",
        "weights-only": "#10b981",
        "buffer-only": "#8b5cf6",
    }
    labels = {
        "solo": "Solo",
        "shared": "Shared",
        "shuffled": "Shuffled",
        "weights-only": "Weights-Only",
        "buffer-only": "Buffer-Only",
    }

    md: List[str] = [
        "# CML: Car Mistake Learner — Experiment Report",
        "",
        "## 1. Research Question & Hypothesis",
        "Do cars that start with knowledge of other cars' mistakes learn unseen mazes faster than cars learning alone?",
        "",
    ]

    for size, res in sorted(results_by_size.items()):
        ci_ep = res["ci_95_episodes_to_80"]  # type: ignore[assignment]
        censored = res["censored_counts"]  # type: ignore[assignment]
        wilcoxon = res["wilcoxon"]  # type: ignore[assignment]
        other_ci = res["other_metrics_ci"]  # type: ignore[assignment]
        zero_shot = res["zero_shot_gap"]  # type: ignore[assignment]
        active_conds = [c for c in ("solo", "shared", "shuffled", "weights-only", "buffer-only") if c in ci_ep]

        chart_path = out / f"episodes_to_80_{size}x{size}.svg"
        bars = [
            (labels[c], ci_ep[c][0], ci_ep[c][1], ci_ep[c][2], colors[c])
            for c in active_conds
        ]
        generate_bar_chart_svg(
            title=f"{size}x{size} Unseen Maps: Episodes to 80% Success (95% CI)",
            y_label="Episodes to 80% Success",
            bars=bars,
            out_path=chart_path,
        )

        md.extend([
            f"## {size}x{size} Unseen-Map Experiment ({res['n_seeds']} seeds x {res['n_maps_per_seed']} maps, budget={res['budget']})",
            f"- **Prior KB Training Cost**: {res['kb_training_episodes']} episodes, {res['kb_training_steps']} steps (KB v{res['kb_version']}, {res['kb_buffer_size']} mistakes buffered).",
            f"- **Chart**: `{chart_path.name}`",
            "",
            "### Primary Measure: Episodes to 80% Success",
            "| Condition | Mean Episodes | 95% CI | Never Reached 80% (out of 100) |",
            "|---|---:|---:|---:|",
        ])
        for c in active_conds:
            m, lo, hi = ci_ep[c]
            md.append(f"| {labels[c]} | {m:.2f} | [{lo:.2f}, {hi:.2f}] | {censored[c]} |")

        md.extend([
            "",
            "### Paired Wilcoxon Signed-Rank Tests (Seed-Level Means)",
            f"- **Shared vs Solo**: W={wilcoxon['shared_vs_solo']['W']:.1f}, z={wilcoxon['shared_vs_solo']['z']:.3f}, p={wilcoxon['shared_vs_solo']['p_value']:.4f}",
            f"- **Shared vs Shuffled**: W={wilcoxon['shared_vs_shuffled']['W']:.1f}, z={wilcoxon['shared_vs_shuffled']['z']:.3f}, p={wilcoxon['shared_vs_shuffled']['p_value']:.4f}",
            f"- **Shuffled vs Solo**: W={wilcoxon['shuffled_vs_solo']['W']:.1f}, z={wilcoxon['shuffled_vs_solo']['z']:.3f}, p={wilcoxon['shuffled_vs_solo']['p_value']:.4f}",
            "",
            "### Secondary Measures (Mean [95% CI])",
            "| Condition | Success Rate | Finish Time | Crashes/Ep | Path Efficiency | Dead-End Entries | Loops/Ep |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for c in active_conds:
            oc = other_ci[c]
            md.append(
                f"| {labels[c]} "
                f"| {oc['success_rate'][0]:.3f} [{oc['success_rate'][1]:.3f}, {oc['success_rate'][2]:.3f}] "
                f"| {oc['finish_time'][0]:.1f} "
                f"| {oc['crashes'][0]:.2f} "
                f"| {oc['path_efficiency'][0]:.3f} "
                f"| {oc['dead_ends'][0]:.2f} "
                f"| {oc['loops'][0]:.2f} |"
            )

        md.extend([
            "",
            "### Zero-Shot Generalization Gap (Training vs Unseen, No Extra Practice)",
            "| Condition | Train Success | Unseen Success | Gap |",
            "|---|---:|---:|---:|",
        ])
        for c in active_conds:
            zs = zero_shot[c]
            md.append(
                f"| {labels[c]} | {zs['train_success']:.3f} | {zs['unseen_success']:.3f} | {zs['generalization_gap']:.3f} |"
            )
        md.append("")

    md.extend([
        "## Elimination Race Demo (6 -> 3 -> 2 -> 1)",
        f"- **Winner**: {race_result['winner']}",
        f"- **Winner Extra Training Success Rate** ({race_result['winner_extra_episodes']} episodes): {race_result['winner_extra_success_rate']:.3f}",
        f"- **Final KB Version**: v{race_result['final_kb_version']}",
        "",
    ])

    report_path = out / "report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# Automatic Post-Race Report (CSV + HTML + Matplotlib Charts)
# ---------------------------------------------------------------------------

@dataclass
class CarRoundMetrics:
    """Computed metrics for one car in a single race round."""

    race_id: str
    round: int
    car_id: str
    map_seed: Optional[int]
    rank: int
    finished: bool
    finish_time: Optional[int]
    winner: bool
    crashes: int
    wrong_turns: int
    dead_ends: int
    loops: int
    steps_on_oil: int
    steps_taken: int
    shortest_path_length: Optional[int]
    efficiency: Optional[float]
    delta_time: Optional[int]
    delta_mistakes: Optional[int]
    kb_entries_added: int
    cells_travelled: int = 0
    t_score: Optional[int] = None
    time_gap: Optional[int] = None
    extra_wrong_steps: int = 0

    @property
    def total_mistakes(self) -> int:
        return self.crashes + self.wrong_turns + self.dead_ends + self.loops


def _get_field(rec: Union[StepRecord, Mapping[str, Any]], key: str, default: Any = None) -> Any:
    if isinstance(rec, Mapping):
        return rec.get(key, default)
    return getattr(rec, key, default)


def compute_efficiency(shortest_path_length: Optional[int], cells_travelled: int, finished: bool) -> Optional[float]:
    """Return shortest_path_length / cells_travelled for finished cars only, else None."""
    if not finished or shortest_path_length is None or cells_travelled <= 0:
        return None
    return min(1.0, float(shortest_path_length) / float(cells_travelled))


def rank_car_metrics(rows: List[CarRoundMetrics]) -> List[CarRoundMetrics]:
    """Rank cars: finished cars first (by t_score / finish_time asc), then unfinished cars."""
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            0 if r.finished else 1,
            r.t_score if r.t_score is not None else (r.finish_time if r.finish_time is not None else 10**9),
            r.total_mistakes,
            r.steps_taken,
            r.car_id,
        ),
    )
    has_finisher = any(r.finished for r in sorted_rows)
    for idx, row in enumerate(sorted_rows, start=1):
        row.rank = idx
        row.winner = has_finisher and idx == 1 and row.finished
    return sorted_rows


def _resolve_map(
    grid_map: Union[GridMap, Mapping[int, GridMap]],
    map_seed: Optional[int],
) -> Optional[GridMap]:
    if isinstance(grid_map, GridMap):
        return grid_map
    if map_seed is not None and map_seed in grid_map:
        return grid_map[map_seed]
    if grid_map:
        return next(iter(grid_map.values()))
    return None


def analyze_race_logs(
    step_logs: Sequence[Union[StepRecord, Mapping[str, Any]]],
    grid_map: Union[GridMap, Mapping[int, GridMap]],
    race_id: str = "1",
    kb_entries_added_by_round: Optional[Mapping[int, int]] = None,
) -> List[CarRoundMetrics]:
    """Aggregate raw step logs into ranked per-round, per-car metrics."""
    kb_map = kb_entries_added_by_round or {}
    grouped: Dict[Tuple[int, str], List[Union[StepRecord, Mapping[str, Any]]]] = {}
    for rec in step_logs:
        rnd = _get_field(rec, "round", 1)
        rnd_int = int(rnd) if rnd is not None else 1
        car_id = str(_get_field(rec, "car_id", "unknown") or "unknown")
        grouped.setdefault((rnd_int, car_id), []).append(rec)

    rounds_present = sorted({rnd for rnd, _ in grouped.keys()})
    all_rows: List[CarRoundMetrics] = []
    prev_by_car: Dict[str, CarRoundMetrics] = {}

    for rnd in rounds_present:
        round_rows: List[CarRoundMetrics] = []
        car_ids = sorted({cid for r, cid in grouped.keys() if r == rnd})
        kb_added = int(kb_map.get(rnd, 0))

        for cid in car_ids:
            recs = sorted(
                grouped[(rnd, cid)],
                key=lambda x: int(_get_field(x, "t", 0) or 0),
            )
            map_seed_val = _get_field(recs[0], "map_seed", None)
            map_seed = int(map_seed_val) if map_seed_val is not None else None
            gm = _resolve_map(grid_map, map_seed)
            shortest = astar_shortest_path(gm) if gm is not None else None

            crashes = sum(
                1 for r in recs
                if bool(_get_field(r, "crash", False)) or _get_field(r, "outcome") == "crash"
            )
            wrong_turns = sum(
                1 for r in recs
                if bool(_get_field(r, "wrong_step", False)) or _get_field(r, "outcome") == "wrong turn"
            )
            dead_ends = sum(
                1 for r in recs
                if bool(_get_field(r, "dead_end", False)) or _get_field(r, "outcome") == "dead end"
            )
            loops = sum(
                1 for r in recs
                if bool(_get_field(r, "loop", False)) or _get_field(r, "outcome") == "loop"
            )
            steps_on_oil = sum(1 for r in recs if bool(_get_field(r, "on_oil", False)))

            finished = any(bool(_get_field(r, "finished", False)) for r in recs)
            if not finished and gm is not None:
                # Also detect finish if final logged position matches gm.finish
                last_pos = _get_field(recs[-1], "position", None)
                if last_pos is not None and tuple(last_pos) == gm.finish:
                    finished = True

            steps_taken = len(recs)
            cells_moved_sum = sum(int(_get_field(r, "cells_moved", 0) or 0) for r in recs)
            cells_travelled = cells_moved_sum if cells_moved_sum > 0 else steps_taken
            finish_time = steps_taken if finished else None
            t_score = (steps_taken + crashes + 2 * steps_on_oil) if finished else None
            eff = compute_efficiency(shortest, cells_travelled, finished)

            prev = prev_by_car.get(cid)
            delta_time: Optional[int] = None
            delta_mistakes: Optional[int] = None
            cur_mistakes = crashes + wrong_turns + dead_ends + loops
            if prev is not None:
                delta_mistakes = cur_mistakes - prev.total_mistakes
                if finish_time is not None and prev.finish_time is not None:
                    delta_time = finish_time - prev.finish_time

            row = CarRoundMetrics(
                race_id=str(race_id),
                round=rnd,
                car_id=cid,
                map_seed=map_seed,
                rank=0,
                finished=finished,
                finish_time=finish_time,
                winner=False,
                crashes=crashes,
                wrong_turns=wrong_turns,
                dead_ends=dead_ends,
                loops=loops,
                steps_on_oil=steps_on_oil,
                steps_taken=steps_taken,
                shortest_path_length=shortest,
                efficiency=eff,
                delta_time=delta_time,
                delta_mistakes=delta_mistakes,
                kb_entries_added=kb_added,
                cells_travelled=cells_travelled,
                t_score=t_score,
            )
            round_rows.append(row)

        ranked = rank_car_metrics(round_rows)
        winner_row = next((r for r in ranked if r.winner), None)
        if winner_row is not None:
            for r in ranked:
                if r.t_score is not None and winner_row.t_score is not None:
                    r.time_gap = r.t_score - winner_row.t_score
                r.extra_wrong_steps = max(0, r.wrong_turns - winner_row.wrong_turns)
        else:
            for r in ranked:
                r.extra_wrong_steps = r.wrong_turns
        for row in ranked:
            prev_by_car[row.car_id] = row
        all_rows.extend(ranked)

    return all_rows


def _render_race_charts_matplotlib(
    step_logs: Sequence[Union[StepRecord, Mapping[str, Any]]],
    rows: List[CarRoundMetrics],
    grid_map: Union[GridMap, Mapping[int, GridMap]],
    out_dir: Path,
) -> Tuple[bool, List[str]]:
    """Render route, mistake heatmap, and learning curve PNGs using matplotlib."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return False, []

    created: List[str] = []
    gm = _resolve_map(grid_map, None)

    # 1. Route of each car
    if gm is not None:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(gm.cells, cmap="gray_r", origin="upper")
        by_car: Dict[str, List[Tuple[int, int]]] = {}
        for rec in step_logs:
            pos = _get_field(rec, "position", None)
            cid = str(_get_field(rec, "car_id", "unknown") or "unknown")
            if pos is not None:
                by_car.setdefault(cid, []).append((int(pos[0]), int(pos[1])))
        for cid, pts in sorted(by_car.items()):
            if pts:
                ys = [p[0] for p in pts]
                xs = [p[1] for p in pts]
                ax.plot(xs, ys, marker=".", markersize=3, linewidth=1.5, label=cid)
        ax.scatter([gm.start[1]], [gm.start[0]], c="lime", s=80, marker="s", label="Start", zorder=5)
        ax.scatter([gm.finish[1]], [gm.finish[0]], c="gold", s=100, marker="*", label="Finish", zorder=5)
        ax.set_title("Car Routes")
        ax.legend(loc="upper right", fontsize=7)
        fig.tight_layout()
        p1 = out_dir / "routes.png"
        fig.savefig(p1, dpi=130)
        plt.close(fig)
        created.append(p1.name)

        # 2. Mistake heatmap
        heat = [[0] * gm.size for _ in range(gm.size)]
        for rec in step_logs:
            outcome = _get_field(rec, "outcome", "good")
            pos = _get_field(rec, "position", None)
            if outcome in MISTAKE_OUTCOMES and pos is not None:
                r, c = int(pos[0]), int(pos[1])
                if 0 <= r < gm.size and 0 <= c < gm.size:
                    heat[r][c] += 1
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(heat, cmap="hot", origin="upper")
        fig.colorbar(im, ax=ax, label="Mistake Count")
        ax.set_title("Mistake Heatmap")
        fig.tight_layout()
        p2 = out_dir / "mistake_heatmap.png"
        fig.savefig(p2, dpi=130)
        plt.close(fig)
        created.append(p2.name)

    # 3. Learning curve across rounds
    rounds = sorted({r.round for r in rows})
    if rounds:
        avg_mistakes = []
        avg_times = []
        for rnd in rounds:
            r_rows = [r for r in rows if r.round == rnd]
            avg_mistakes.append(sum(r.total_mistakes for r in r_rows) / len(r_rows))
            fin_times = [r.finish_time for r in r_rows if r.finish_time is not None]
            avg_times.append(sum(fin_times) / len(fin_times) if fin_times else float("nan"))

        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(rounds, avg_mistakes, marker="o", color="crimson", label="Avg Mistakes")
        ax1.set_xlabel("Round")
        ax1.set_ylabel("Avg Mistakes", color="crimson")
        ax2 = ax1.twinx()
        ax2.plot(rounds, avg_times, marker="s", color="royalblue", label="Avg Finish Time")
        ax2.set_ylabel("Avg Finish Time (steps)", color="royalblue")
        ax1.set_title("Learning Curve Across Rounds")
        fig.tight_layout()
        p3 = out_dir / "learning_curve.png"
        fig.savefig(p3, dpi=130)
        plt.close(fig)
        created.append(p3.name)

    return True, created


def build_plain_summary(rows: List[CarRoundMetrics]) -> str:
    """Build a short factual summary strictly from logged numbers."""
    if not rows:
        return "No step logs were recorded for this race, so no car metrics are available."

    last_round = max(r.round for r in rows)
    final_rows = [r for r in rows if r.round == last_round]
    total_cars = len({r.car_id for r in rows})
    finishers = [r for r in final_rows if r.finished]

    parts: List[str] = [
        f"Across {len({r.round for r in rows})} round(s) with {total_cars} car(s), "
        f"{len(finishers)} of {len(final_rows)} car(s) in the final round (Round {last_round}) reached the finish."
    ]

    winners = [r for r in final_rows if r.winner]
    if winners:
        w = winners[0]
        eff_str = f"{w.efficiency:.2f}" if w.efficiency is not None else "N/A"
        parts.append(
            f"The winner was {w.car_id} with a finish time of {w.finish_time} steps "
            f"(path efficiency {eff_str}, {w.total_mistakes} total mistakes)."
        )
    else:
        parts.append("Zero cars finished the final round, so no winner was declared.")

    most_mistakes = max(final_rows, key=lambda r: r.total_mistakes)
    fewest_mistakes = min(final_rows, key=lambda r: r.total_mistakes)
    parts.append(
        f"In Round {last_round}, mistake counts ranged from {fewest_mistakes.total_mistakes} "
        f"({fewest_mistakes.car_id}) to {most_mistakes.total_mistakes} ({most_mistakes.car_id})."
    )

    rounds = sorted({r.round for r in rows})
    if len(rounds) >= 2:
        r1_rows = [r for r in rows if r.round == rounds[0]]
        r1_avg_m = sum(r.total_mistakes for r in r1_rows) / len(r1_rows)
        rn_avg_m = sum(r.total_mistakes for r in final_rows) / len(final_rows)
        parts.append(
            f"Average mistakes per car changed from {r1_avg_m:.1f} in Round {rounds[0]} "
            f"to {rn_avg_m:.1f} in Round {last_round}."
        )

    return " ".join(parts)


def generate_race_report(
    step_logs: Sequence[Union[StepRecord, Mapping[str, Any]]],
    grid_map: Union[GridMap, Mapping[int, GridMap]],
    race_id: str = "1",
    kb_entries_added_by_round: Optional[Mapping[int, int]] = None,
    output_base_dir: str | Path = "reports",
) -> Dict[str, Any]:
    """Generate CSV metrics, matplotlib charts, and HTML report in reports/race_<id>/."""
    out_dir = Path(output_base_dir) / f"race_{race_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = analyze_race_logs(
        step_logs=step_logs,
        grid_map=grid_map,
        race_id=race_id,
        kb_entries_added_by_round=kb_entries_added_by_round,
    )

    # Write CSV
    csv_path = out_dir / "metrics.csv"
    fieldnames = [
        "race_id", "round", "car_id", "map_seed", "rank", "finished", "finish_time",
        "t_score", "time_gap", "extra_wrong_steps",
        "winner", "crashes", "wrong_turns", "dead_ends", "loops", "steps_on_oil",
        "steps_taken", "cells_travelled", "shortest_path_length", "efficiency", "delta_time",
        "delta_mistakes", "kb_entries_added",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "race_id": r.race_id,
                "round": r.round,
                "car_id": r.car_id,
                "map_seed": "" if r.map_seed is None else r.map_seed,
                "rank": r.rank,
                "finished": r.finished,
                "finish_time": "" if r.finish_time is None else r.finish_time,
                "t_score": "" if r.t_score is None else r.t_score,
                "time_gap": "" if r.time_gap is None else r.time_gap,
                "extra_wrong_steps": r.extra_wrong_steps,
                "winner": r.winner,
                "crashes": r.crashes,
                "wrong_turns": r.wrong_turns,
                "dead_ends": r.dead_ends,
                "loops": r.loops,
                "steps_on_oil": r.steps_on_oil,
                "steps_taken": r.steps_taken,
                "cells_travelled": r.cells_travelled,
                "shortest_path_length": "" if r.shortest_path_length is None else r.shortest_path_length,
                "efficiency": "" if r.efficiency is None else f"{r.efficiency:.4f}",
                "delta_time": "" if r.delta_time is None else r.delta_time,
                "delta_mistakes": "" if r.delta_mistakes is None else r.delta_mistakes,
                "kb_entries_added": r.kb_entries_added,
            })

    charts_ok, chart_files = _render_race_charts_matplotlib(step_logs, rows, grid_map, out_dir)
    summary_text = build_plain_summary(rows)

    # Write HTML report
    def fmt_opt(val: Any, fmt: str = "{}") -> str:
        return "N/A" if val is None else fmt.format(val)

    table_rows_html = []
    for r in rows:
        table_rows_html.append(
            "<tr>"
            f"<td>{r.round}</td><td>{r.rank}</td><td>{html.escape(r.car_id)}</td>"
            f"<td>{'Yes' if r.finished else 'No'}</td>"
            f"<td>{fmt_opt(r.finish_time)}</td>"
            f"<td>{fmt_opt(r.t_score)}</td>"
            f"<td>{fmt_opt(r.time_gap, '{:+d}')}</td>"
            f"<td>{r.extra_wrong_steps}</td>"
            f"<td>{'Winner' if r.winner else ''}</td>"
            f"<td>{r.crashes}</td><td>{r.wrong_turns}</td><td>{r.dead_ends}</td>"
            f"<td>{r.loops}</td><td>{r.steps_on_oil}</td>"
            f"<td>{r.steps_taken}</td><td>{fmt_opt(r.shortest_path_length)}</td>"
            f"<td>{fmt_opt(r.efficiency, '{:.3f}')}</td>"
            f"<td>{fmt_opt(r.delta_time, '{:+d}')}</td>"
            f"<td>{fmt_opt(r.delta_mistakes, '{:+d}')}</td>"
            f"<td>{r.kb_entries_added}</td>"
            "</tr>"
        )

    charts_html = (
        "".join(f'<img src="{html.escape(c)}" alt="{html.escape(c)}" style="max-width:480px;margin:8px;"/>' for c in chart_files)
        if charts_ok and chart_files
        else "<p><em>Matplotlib charts not generated (matplotlib is not installed or no positional data was logged).</em></p>"
    )

    html_content = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>CML Race Report — Race {html.escape(str(race_id))}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1f2937; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 12px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 6px 8px; text-align: right; }}
  th {{ background: #f3f4f6; }}
  td:nth-child(3), th:nth-child(3), td:nth-child(6), th:nth-child(6) {{ text-align: left; }}
</style>
</head>
<body>
  <h1>CML Race Report — Race {html.escape(str(race_id))}</h1>
  <p><strong>Summary:</strong> {html.escape(summary_text)}</p>
  <h2>Results, Mistakes, Path Quality &amp; Learning</h2>
  <table>
    <thead>
      <tr>
        <th>Round</th><th>Rank</th><th>Car</th><th>Finished</th><th>Finish Time</th><th>T</th><th>Gap</th><th>Extra Wrong</th><th>Winner</th>
        <th>Crashes</th><th>Wrong Turns</th><th>Dead Ends</th><th>Loops</th><th>On Oil</th>
        <th>Steps</th><th>A* Shortest</th><th>Efficiency</th><th>&Delta; Time</th><th>&Delta; Mistakes</th><th>KB Added</th>
      </tr>
    </thead>
    <tbody>
      {"".join(table_rows_html) if table_rows_html else '<tr><td colspan="17" style="text-align:center;">No race data logged.</td></tr>'}
    </tbody>
  </table>
  <h2>Charts</h2>
  <div>{charts_html}</div>
</body>
</html>
"""
    html_path = out_dir / "report.html"
    html_path.write_text(html_content, encoding="utf-8")

    return {
        "race_id": str(race_id),
        "output_dir": str(out_dir),
        "csv_path": str(csv_path),
        "html_path": str(html_path),
        "rows": rows,
        "charts_generated": chart_files,
        "summary": summary_text,
    }

