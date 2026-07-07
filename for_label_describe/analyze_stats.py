#!/usr/bin/env python
"""Analyze pipeline statistics reports.

Usage:
    python analyze_stats.py                                    # analyze latest report
    python analyze_stats.py logs/pipeline_stats_xxx.json       # analyze specific report
    python analyze_stats.py --all                              # compare all reports
    python analyze_stats.py --last 5                           # compare last 5 reports
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


def load_report(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_reports(log_dir: Path = None) -> list[Path]:
    if log_dir is None:
        log_dir = Path(__file__).resolve().parent / "logs"
    reports = sorted(log_dir.glob("pipeline_stats_*.json"))
    return reports


def print_single(report: dict, path: Path):
    """Print detailed analysis of a single stats report."""
    ri = report.get("run_info", {})
    es = report.get("entry_summary", {})
    mc = report.get("model_calls", {})
    sr = report.get("spatial_relations", {})
    jp = report.get("json_parsing", {})
    st = report.get("steps", {})
    pc = report.get("pipeline_config", {})

    print(f"\n{'='*65}")
    print(f"  Report: {path.name}")
    print(f"{'='*65}")
    print(f"  Run:       {ri.get('started_at', '?')[:19]}")
    print(f"  Duration:  {ri.get('elapsed_min', 0)} min ({ri.get('elapsed_sec', 0)} sec)")
    print(f"  Avg/entry: {ri.get('avg_sec_per_entry', 0)} sec")
    print(f"  Model:     {pc.get('model', '?')} | "
          f"Advanced: {pc.get('advanced_model', 'none')}")
    print()

    # Entry summary
    print(f"  ── Entry Summary ──")
    total = es.get("total", 0)
    print(f"  Total:      {total}")
    print(f"  Completed:  {es.get('completed', 0)} ({es.get('success_rate', 0)}%)")
    print(f"  Unknown:    {es.get('unknown', 0)}")
    print(f"  Errors:     {es.get('errors', 0)}")
    print()

    # Model calls
    print(f"  ── Model Calls ──")
    p_total = mc.get("primary_model", 0)
    a_total = mc.get("advanced_model", 0)
    print(f"  Primary:    {p_total}")
    print(f"  Advanced:   {a_total} "
          f"(success: {mc.get('advanced_model_successes', 0)}, "
          f"rate: {mc.get('advanced_success_rate', 0)}%)")

    # Call breakdown
    if total > 0:
        desc_calls = 1 + 1  # subject + final_sentence per entry
        obj_count_hint = (p_total - desc_calls * total - sr.get("lvlm_calls", 0))
        print(f"    ~{desc_calls * total} for subject_desc + final_sentence")
        print(f"    ~{obj_count_hint} for object_descriptions")
        print(f"    ~{sr.get('lvlm_calls', 0)} for LVLM spatial refinement")
    print()

    # Spatial relations
    print(f"  ── Spatial Relations ──")
    s_total = sr.get("total_decisions", 0)
    print(f"  Decisions:   {s_total}")
    print(f"    Rule-certain:  {sr.get('rule_certain', 0)} "
          f"({round(sr.get('rule_certain',0)/s_total*100,1) if s_total else 0}%)")
    print(f"    Rule-uncertain:{sr.get('rule_uncertain', 0)} "
          f"({round(sr.get('rule_uncertain',0)/s_total*100,1) if s_total else 0}%)")
    print(f"  LVLM calls:  {sr.get('lvlm_calls', 0)}")
    print(f"    Success:    {sr.get('lvlm_success', 0)}")
    print(f"    Fallback:   {sr.get('lvlm_fallback', 0)}")
    print(f"  Conflicts:   {sr.get('direction_conflicts_detected', 0)}")
    print()

    # Steps
    print(f"  ── Steps ──")
    success = st.get("success", {})
    failure = st.get("failure", {})
    for step in ["subject_position", "subject_description",
                 "object_descriptions", "spatial_relations", "final_sentence"]:
        key = f"step_{step}"
        s = success.get(key, 0)
        f = failure.get(key, 0)
        status = "OK" if f == 0 else f"WARN ({f} failures)"
        print(f"  {step:25s}  success={s:3d}  failure={f}  {status}")
    print()

    # JSON parse
    print(f"  ── JSON Parsing ──")
    print(f"  Failures:   {jp.get('parse_failures', 0)}")
    print()

    # Errors
    errors = report.get("error_details", [])
    unknowns = report.get("unknown_details", [])
    if errors:
        print(f"  ── Errors ({len(errors)}) ──")
        for e in errors[:10]:
            print(f"  {e.get('filename', '?')}: {e.get('reason', '?')[:100]}")
        print()
    if unknowns:
        print(f"  ── Unknown entries ({len(unknowns)}) ──")
        for u in unknowns[:10]:
            print(f"  {u.get('filename', '?')}: {u.get('reason', '?')[:100]}")
        print()

    # Slowest entries
    times = report.get("per_entry_times", [])
    if times:
        slowest = sorted(times, key=lambda x: x.get("elapsed_sec", 0), reverse=True)[:5]
        print(f"  ── Slowest 5 entries ──")
        for t in slowest:
            print(f"  {t.get('filename', '?')}: {t.get('elapsed_sec', 0)}s "
                  f"({t.get('outcome', '?')})")
        print()


def print_comparison(reports: list[Path]):
    """Print a comparison table across multiple reports."""
    if not reports:
        print("No reports found.")
        return

    print(f"\n{'='*100}")
    print(f"  COMPARISON ACROSS {len(reports)} RUNS")
    print(f"{'='*100}")
    header = (f"{'Date':<20} {'Total':>6} {'Done':>6} {'Unk':>5} {'Err':>5} "
              f"{'Rate':>7} {'1st':>5} {'Adv':>5} {'Rule%':>7} {'Time':>7}")
    print(header)
    print("-" * 100)

    for path in reports:
        r = load_report(path)
        ri, es, mc, sr = (r.get(k, {}) for k in
                           ("run_info", "entry_summary", "model_calls", "spatial_relations"))
        date_str = path.stem.replace("pipeline_stats_", "")[:14]
        try:
            dt = datetime.strptime(date_str, "%Y%m%d_%H%M%S")
            date_str = dt.strftime("%m-%d %H:%M:%S")
        except ValueError:
            pass

        total = es.get("total", 0)
        s_total = sr.get("total_decisions", 0)
        rule_pct = (round(sr.get("rule_certain", 0) / s_total * 100, 1)
                    if s_total else 0)

        print(f"{date_str:<20} {total:>6} {es.get('completed',0):>6} "
              f"{es.get('unknown',0):>5} {es.get('errors',0):>5} "
              f"{es.get('success_rate',0):>6.1f}% "
              f"{mc.get('primary_model',0):>5} {mc.get('advanced_model',0):>5} "
              f"{rule_pct:>6.1f}% "
              f"{ri.get('elapsed_min',0):>6.1f}m")
    print()


def main():
    parser = argparse.ArgumentParser(description="Analyze pipeline stats reports")
    parser.add_argument("report", nargs="?", default="",
                        help="Specific report file to analyze")
    parser.add_argument("--all", action="store_true",
                        help="Compare all reports")
    parser.add_argument("--last", type=int, default=0,
                        help="Compare last N reports")
    args = parser.parse_args()

    log_dir = Path(__file__).resolve().parent / "logs"
    reports = find_reports(log_dir)

    if not reports:
        print("No stats reports found in", log_dir)
        return 1

    if args.report:
        path = Path(args.report)
        if not path.exists():
            print(f"Report not found: {args.report}")
            return 1
        print_single(load_report(path), path)
    elif args.all:
        print_comparison(reports)
        # Also print the latest one in detail
        print_single(load_report(reports[-1]), reports[-1])
    elif args.last > 0:
        print_comparison(reports[-args.last:])
    else:
        # Default: analyze latest report
        latest = reports[-1]
        print_single(load_report(latest), latest)
        # Also show comparison if there are multiple reports
        if len(reports) > 1:
            print_comparison(reports[-5:] if len(reports) >= 5 else reports)

    return 0


if __name__ == "__main__":
    sys.exit(main())
