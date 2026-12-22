"""Optimize one maize nitrogen schedule across weather years and report weather categories.

PLOT SAVED SEARCH HISTORY ONLY (no DSSAT, weather files, or template required):
    python maize_multiyear.py --mode search-report --experiment-dir output/multiyear/threshold_35yr
Creates short filenames in the experiment's search_plots/ folder.
Older candidate logs use evaluation-order colors; newly recorded generation
fields are used automatically when present. Verification reruns are excluded.

Place this script beside templates/ and weather/ in your existing project.
Requires numpy, matplotlib (unless --no-plots), and your working DSSAT runtime.

FIRST: list/categorize every available year without running DSSAT:
    python maize_multiyear_threshold.py --mode weather --years all

FULL-DATA initial experiment: stronger yield-reference search, three seeds:
    python maize_multiyear_threshold.py --mode threshold --years all --population 20 --generations 30 --seeds 1 2 3 --reference-population 40 --reference-generations 60 --yield-loss-pcts 1 3 5 --budget 300

LARGER experiment after inspecting runtime and convergence:
    python maize_multiyear_threshold.py --mode threshold --years all --population 40 --generations 60 --seeds 1 2 3 4 5 --reference-population 40 --reference-generations 100 --yield-loss-pcts 1 3 5 --budget 300

--years all discovers UKLEyy01.WTH files directly in --weather-dir.
Use --exclude-years 2025 to explicitly omit a year with incomplete weather. The selected
list/count is printed. To select exactly your intended years, provide an
inclusive range or list instead. The original 1990-2025 date support remains.

Threshold mode runs Stage A yield maximization across reference seeds, fixes
one highest-found MEAN yield reference, then runs Stage B nitrogen minimization
for every loss percentage and Stage B seed. Stage A population/generations/
seeds can be set separately; omitted reference settings inherit Stage B values.
The reference remains fixed throughout Stage B. Exact nitrogen ties use higher
mean yield. The yield threshold applies to the overall mean across years.

Weather categories are descriptive and do not change the objective. Defaults:
--weather-start-doy 121 --weather-end-doy 273 (roughly May-September).
These are provisional fixed-season DOYs to align with your maize study window.
Rainfall dry/normal/wet and temperature cool/typical/hot use empirical terciles
of the selected weather-year dataset in that window. Ties stay together; equal
weather is never split arbitrarily. Labels are relative to this dataset/window,
not formal drought classifications or an external climate normal.
Also reports days with TMAX >= --hot-day-threshold (default 30 C), the longest
spell with rain < --dry-day-rain-mm (default 1 mm/day), and >=20 mm rain days.

Outputs include yield_reference.json, threshold_summary.csv, experiment_report.json,
seed_comparison/ (application count and total N mean +/- sample SD across seeds,
application-date comparison, and seed_summary.csv),
threshold_comparison.png, weather/weather_years.csv, and weather_report/.
Weather reports keep each seed separately, with per-year and category CSVs,
yield boxplots by rainfall/temperature, weather scatter plots, and a rainfall
x temperature heatmap. Plots select the least-N reported seed per tolerance;
the CSVs retain all reported seeds. Final schedules are verified in DSSAT.

To report an EXISTING threshold experiment without rerunning DSSAT:
    python maize_multiyear_threshold.py --mode report --years all --experiment-dir "path/to/saved/threshold_experiment"
Classification may use all historical weather years even if the saved experiment
used only three years. Weather inputs for evaluated years must match their saved
hashes. The report uses the same saved schedules and generates a new report folder.

Existing --mode prepare/test/optimize and --objective weighted/yield are retained.
The weighted objective remains mean(0.5*HARWT/13000 - 0.5*planned_N/300).
DSSAT outputs are cached across stages/seeds during one invocation and rescored
for the active objective. A checkpoint is not a resumable optimizer.

Windows defaults: C:/DSSAT48 and C:/DSSAT48/DSCSM048.EXE. On Linux, retain your
working --dssat-root and --exe options. --omit-model retains a B <batch> command.
Only one optimizer can use a given DSSAT runtime at a time. Runs here are serial.

Original representation: 1-15 applications, integer 20-300 kg N/ha per application,
total planned N <= budget, default fertilizer window DOY 134-227. Zero-N schedules
are excluded. Each weather year independently resets template initial conditions;
management dates retain the same DOY in leap years. HARWT is Summary.OUT HWAH.
TNLF is NLCM (leached N), not total nitrogen losses through every pathway.
"""

import argparse
import calendar
import copy
import csv
import hashlib
import io
import json
import math
import random
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path
import numpy as np


def write_csv(path, rows, append=False):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not append or not exists:
            writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_years(tokens):
    years = []
    for token in tokens:
        if ":" in token:
            first, last = map(int, token.split(":"))
            if first > last:
                raise ValueError("Year ranges must be ascending.")
            years.extend(range(first, last + 1))
        else:
            years.append(int(token))
    if not years or len(set(years)) != len(years):
        raise ValueError("Provide distinct weather years.")
    if any(year < 1990 or year > 2025 for year in years):
        raise ValueError(
            "This driver is configured for your 1990-2025 weather dataset."
        )
    return tuple(sorted(years))


def parse_schedule(text):
    return sorted(tuple(map(int, pair.split(":"))) for pair in text.split(","))


def resolve_years(tokens, weather_dir, exclude_years=None):
    """'all' discovers the existing UKLEyy01.WTH files, never an assumed year range."""
    if any(str(token).lower() == "all" for token in tokens):
        if len(tokens) != 1:
            raise ValueError(
                "Use --years all by itself, or provide explicit years/ranges."
            )
        folder = Path(weather_dir).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Weather directory not found: {folder}")
        discovered = []
        for path in folder.iterdir():
            match = re.fullmatch(r"UKLE(\d{2})01\.WTH", path.name)
            if path.is_file() and match:
                yy = int(match.group(1))
                discovered.append(str(1900 + yy if yy >= 90 else 2000 + yy))
        if not discovered:
            raise ValueError(
                f"No UKLEyy01.WTH weather files found directly in {folder}."
            )
        selected = parse_years(discovered)
    else:
        selected = parse_years(tokens)
    excluded = set(parse_years(exclude_years)) if exclude_years else set()
    selected = tuple(year for year in selected if year not in excluded)
    if not selected:
        raise ValueError("No weather years remain after --exclude-years.")
    return selected


def check_weather(path, year):
    """Require complete, nonmissing daily weather for the stated year."""
    seen = set()
    records = []
    expected_days = 366 if calendar.isleap(year) else 365
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if len(fields) < 5 or not fields[0].isdigit():
            continue
        code = fields[0]
        date = int(code)
        observed_year = date // 1000
        if len(code) <= 5:
            observed_year += 1900 if observed_year >= 90 else 2000
        doy = date % 1000
        if observed_year != year or not 1 <= doy <= expected_days or doy in seen:
            raise ValueError(
                f"Wrong year, duplicate, or invalid weather date in {path}: {code}"
            )
        values = [float(x) for x in fields[1:5]]
        if any(not math.isfinite(x) or x <= -90 for x in values):
            invalid = ", ".join(
                f"{name}={value:g}"
                for name, value in zip(("SRAD", "TMAX", "TMIN", "RAIN"), values)
                if not math.isfinite(value) or value <= -90
            )
            raise ValueError(
                f"Missing/invalid weather in {path}: {code} ({invalid}). "
                f"Repair the source data or explicitly exclude this year with --exclude-years {year}."
            )
        if values[0] < 0 or values[3] < 0 or values[1] < values[2]:
            raise ValueError(
                f"Invalid radiation, rainfall, or temperature in {path}: {code}"
            )
        seen.add(doy)
        records.append(
            {
                "doy": doy,
                "SRAD": values[0],
                "TMAX": values[1],
                "TMIN": values[2],
                "RAIN": values[3],
            }
        )
    if seen != set(range(1, expected_days + 1)):
        raise ValueError(f"Incomplete daily weather in {path}: {len(seen)} records.")
    return sorted(records, key=lambda row: row["doy"])


def longest_true_run(values):
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def classify_tercile(value, lower, upper, labels):
    # Tied values stay together. Boundaries belong to the middle category;
    # identical seasons are never arbitrarily split into three categories.
    return labels[0] if value < lower else labels[2] if value > upper else labels[1]


def build_weather_context(args, years=None):
    years = (
        tuple(years)
        if years is not None
        else resolve_years(
            args.years, args.weather_dir, getattr(args, "exclude_years", None)
        )
    )
    if not 1 <= args.weather_start_doy <= args.weather_end_doy <= 365:
        raise ValueError(
            "Use a fixed weather window with 1 <= start DOY <= end DOY <= 365."
        )
    if (
        not math.isfinite(args.hot_day_threshold)
        or not math.isfinite(args.dry_day_rain_mm)
        or args.dry_day_rain_mm <= 0
    ):
        raise ValueError(
            "Hot-day temperature must be finite and the dry-day rainfall cutoff must be positive."
        )
    folder = Path(args.weather_dir).expanduser().resolve()
    rows, hashes = [], {}
    for year in years:
        path = folder / f"UKLE{year % 100:02d}01.WTH"
        daily = check_weather(path, year)
        season = [
            row
            for row in daily
            if args.weather_start_doy <= row["doy"] <= args.weather_end_doy
        ]
        rain = [row["RAIN"] for row in season]
        rows.append(
            {
                "weather_year": year,
                "weather_start_doy": args.weather_start_doy,
                "weather_end_doy": args.weather_end_doy,
                "weather_window_days": len(season),
                "weather_rain_mm": float(sum(rain)),
                "weather_mean_temp_c": float(
                    np.mean([(row["TMAX"] + row["TMIN"]) / 2 for row in season])
                ),
                "weather_mean_tmax_c": float(np.mean([row["TMAX"] for row in season])),
                "weather_mean_tmin_c": float(np.mean([row["TMIN"] for row in season])),
                "weather_mean_srad_mj_m2_day": float(
                    np.mean([row["SRAD"] for row in season])
                ),
                "weather_hot_days": sum(
                    row["TMAX"] >= args.hot_day_threshold for row in season
                ),
                "weather_dry_days": sum(value < args.dry_day_rain_mm for value in rain),
                "weather_longest_dry_spell_days": longest_true_run(
                    value < args.dry_day_rain_mm for value in rain
                ),
                "weather_heavy_rain_days_20mm": sum(value >= 20 for value in rain),
            }
        )
        hashes[str(year)] = digest(path)
    rain_lower, rain_upper = map(
        float, np.quantile([row["weather_rain_mm"] for row in rows], [1 / 3, 2 / 3])
    )
    temp_lower, temp_upper = map(
        float, np.quantile([row["weather_mean_temp_c"] for row in rows], [1 / 3, 2 / 3])
    )
    for row in rows:
        row["rainfall_category"] = classify_tercile(
            row["weather_rain_mm"], rain_lower, rain_upper, ("dry", "normal", "wet")
        )
        row["temperature_category"] = classify_tercile(
            row["weather_mean_temp_c"],
            temp_lower,
            temp_upper,
            ("cool", "typical", "hot"),
        )
    definitions = {
        "classification_years": years,
        "weather_start_doy": args.weather_start_doy,
        "weather_end_doy": args.weather_end_doy,
        "date_policy": "The same fixed DOYs in every year, including leap years.",
        "rainfall_method": "Empirical seasonal-rainfall terciles across the selected classification years; ties stay together.",
        "rainfall_lower_tercile_mm": rain_lower,
        "rainfall_upper_tercile_mm": rain_upper,
        "rainfall_rules": {
            "dry": "rain < lower boundary",
            "normal": "lower <= rain <= upper",
            "wet": "rain > upper boundary",
        },
        "rainfall_category_meaning": "Relative low/middle/high rainfall for this dataset and window; not a drought diagnosis or an external climate normal.",
        "temperature_method": "Empirical terciles of seasonal mean (TMAX+TMIN)/2.",
        "temperature_lower_tercile_c": temp_lower,
        "temperature_upper_tercile_c": temp_upper,
        "hot_day_tmax_cutoff_c": args.hot_day_threshold,
        "dry_day_rain_cutoff_mm": args.dry_day_rain_mm,
        "longest_dry_spell_policy": "Consecutive days below the rain cutoff within the fixed window; spells are clipped at its boundaries.",
        "weather_sha256": hashes,
        "category_counts": {
            "rainfall": {
                category: sum(row["rainfall_category"] == category for row in rows)
                for category in ("dry", "normal", "wet")
            },
            "temperature": {
                category: sum(row["temperature_category"] == category for row in rows)
                for category in ("cool", "typical", "hot")
            },
        },
        "method_sources": [
            "https://www.cpc.ncep.noaa.gov/products/predictions/90day/tools.html",
            "https://www.climdex.org/learn/indices/",
        ],
    }
    return {
        "years": years,
        "rows": rows,
        "by_year": {row["weather_year"]: row for row in rows},
        "definitions": definitions,
    }


def save_weather_inventory(folder, context, plt=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "weather_years.csv", context["rows"])
    (folder / "weather_category_definitions.json").write_text(
        json.dumps(context["definitions"], indent=2, allow_nan=False), encoding="utf-8"
    )
    if plt is not None:
        colors = {"dry": "#ce7b31", "normal": "#438d72", "wet": "#397fa9"}
        rows = context["rows"]
        fig, ax = plt.subplots(
            figsize=(max(9, len(rows) * 0.28), 4.7), layout="constrained"
        )
        ax.bar(
            range(len(rows)),
            [row["weather_rain_mm"] for row in rows],
            color=[colors[row["rainfall_category"]] for row in rows],
        )
        ax.set_xticks(
            range(len(rows)), [row["weather_year"] for row in rows], rotation=60
        )
        ax.axhline(
            context["definitions"]["rainfall_lower_tercile_mm"],
            color="#666666",
            linestyle="--",
        )
        ax.axhline(
            context["definitions"]["rainfall_upper_tercile_mm"],
            color="#666666",
            linestyle="--",
        )
        for category in ("dry", "normal", "wet"):
            ax.bar(
                [],
                [],
                color=colors[category],
                label=f"{category.title()} (n={context['definitions']['category_counts']['rainfall'][category]})",
            )
        ax.set(
            xlabel="Weather year",
            ylabel="Rainfall in fixed window (mm)",
            title=f"Rainfall categories | DOY {context['definitions']['weather_start_doy']}–{context['definitions']['weather_end_doy']}",
        )
        ax.legend()
        save_report_figure(fig, folder, "rainfall_by_year", plt)


def save_report_figure(fig, folder, name, plt):
    try:
        for extension in ("png",):
            fig.savefig(
                Path(folder) / f"{name}.{extension}", dpi=250, bbox_inches="tight"
            )
    finally:
        plt.close(fig)


DATE_FIELDS = {
    "SADAT",
    "ICDAT",
    "PDATE",
    "EDATE",
    "RDATE",
    "TDATE",
    "HDATE",
    "SDATE",
    "PFRST",
    "PLAST",
    "FDATE",
    "IDATE",
    "CDATE",
}


def replace_cell(line, start, width, value, left=False):
    text = str(value)
    if len(text) > width:
        raise ValueError(f"Value {text} exceeds a {width}-column DSSAT field.")
    line = line.ljust(start + width)
    text = text.ljust(width) if left else text.rjust(width)
    return line[:start] + text + line[start + width :]


def render_experiment(template, year, schedule, daily_outputs=False):
    """Target known fields; preserve fixed widths and unrelated numbers."""
    lines = template.replace("\x1a", "").splitlines()
    result = []
    header = ""
    in_fertilizer = False
    fertilizer_headers = 0
    seen_dates = set()
    seen_weather = 0
    for line in lines:
        if line.startswith("*EXP.DETAILS"):
            line = f"*EXP.DETAILS: UKLE{year % 100:02d}02MZ SHARED N SCHEDULE; WEATHER {year}"
        if line.startswith("*"):
            in_fertilizer = line.startswith("*FERTILIZERS")
            header = ""
        if in_fertilizer:
            if line.startswith("*"):
                result.append(line)
            elif line.startswith("@F"):
                fertilizer_headers += 1
                result.append(line)
                for doy, amount in schedule:
                    result.append(
                        f" 1 {year % 100:02d}{doy:03d} FE005 AP001"
                        f" {0:5d} {amount:5d} {0:5d} {0:5d} {0:5d} {0:5d} {-99:5d} UREA"
                    )
                result.append("")
            continue
        if line.startswith("@"):
            header = line
        elif header and line.strip() and not line.lstrip().startswith(("!", "*")):
            for field in re.finditer(r"\S+", header):
                key = field.group().rstrip(".")
                start = field.start()
                if key in DATE_FIELDS:
                    value = line[start : start + 5].strip()
                    if value and value != "-99":
                        if len(value) != 5 or not value.isdigit() or value[:2] != "21":
                            raise ValueError(
                                f"Expected a 2021 YYDDD template date at {key}: {value!r}"
                            )
                        doy = int(value[2:])
                        if not 1 <= doy <= 365:
                            raise ValueError(f"Invalid template date: {value}")
                        line = replace_cell(
                            line, start, 5, f"{year % 100:02d}{doy:03d}"
                        )
                        seen_dates.add(key)
                elif key == "WSTA":
                    line = replace_cell(
                        line, start, 8, f"UKLE{year % 100:02d}01", left=True
                    )
                    seen_weather += 1
                elif key in {"NYERS", "NREPS"}:
                    if line[start : start + 5].strip() != "1":
                        raise ValueError(
                            "Use a single-season, single-replicate template (NYERS=NREPS=1)."
                        )
                elif key in {"FNAME", "SUMRY", "FMOPT", "VBOSE"}:
                    value = {"FNAME": "N", "SUMRY": "Y", "FMOPT": "A", "VBOSE": "Y"}[
                        key
                    ]
                    line = replace_cell(line, start, 5, value)
                elif not daily_outputs and key in {
                    "OVVEW",
                    "GROUT",
                    "CAOUT",
                    "WAOUT",
                    "NIOUT",
                    "MIOUT",
                    "DIOUT",
                    "CHOUT",
                    "OPOUT",
                }:
                    line = replace_cell(line, start, 5, "N")
        result.append(line)
    if (
        fertilizer_headers != 1
        or seen_weather != 1
        or not {"SDATE", "PDATE", "ICDAT"} <= seen_dates
    ):
        raise ValueError(
            "Template must have one fertilizer level, one field, and SDATE/PDATE/ICDAT."
        )
    return "\n".join(result).rstrip() + "\n"


def read_summary(path, expected_years):
    """Read all batch runs using fixed column edges, including names with spaces."""
    fields = None
    records = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("@") and "RUNNO" in line and "HWAH" in line:
            fields = [
                (m.group().lstrip("@").rstrip("."), m.end())
                for m in re.finditer(r"\S+", line)
                if m.group() != "@"
            ]
            continue
        if not fields or not line.strip() or not line.lstrip()[0].isdigit():
            continue
        row = {}
        previous = 0
        for key, end in fields:
            row[key] = line[previous:end].strip()
            previous = end
        run = int(row["RUNNO"])
        if run in records or run not in range(1, len(expected_years) + 1):
            raise ValueError(f"Unexpected or repeated DSSAT run number: {run}")
        year = expected_years[run - 1]
        if row.get("EXNAME") != f"UKLE{year % 100:02d}02" or row.get("CR") != "MZ":
            raise ValueError(f"Run {run} has an unexpected experiment/crop: {row}")
        if int(row["TRNO"]) != 1 or int(row["PDAT"]) // 1000 != year:
            raise ValueError(f"Run {run} has an unexpected treatment or planting year.")
        if int(row["SDAT"]) // 1000 != year:
            raise ValueError(f"Run {run} has an unexpected simulation start year.")
        if "WYEAR" in row and int(row["WYEAR"]) != year:
            raise ValueError(
                f"Run {run} used weather year {row['WYEAR']}, expected {year}."
            )
        metrics = {
            "HARWT": "HWAH",
            "TNUP": "NUCM",
            "TNLF": "NLCM",
            "RAIN": "PRCM",
            "CET": "ETCM",
            "actual_n_applied": "NICM",
        }
        record = {"run": run, "weather_year": year, "experiment": row["EXNAME"]}
        for label, column in metrics.items():
            value = float(row[column])
            if not math.isfinite(value):
                raise ValueError(f"Invalid {column} for weather year {year}.")
                # Preserve failed-yield validation; leave missing other metrics blank.
            record[label] = None if value == -99 and label != "HARWT" else value
        if record["HARWT"] < 0:
            raise ValueError(
                f"Missing/failed yield for weather year {year}; not assigned zero."
            )
        for column in ("SDAT", "PDAT", "MDAT", "HDAT"):
            record[column] = int(row[column])
        records[run] = record
    if len(records) != len(expected_years):
        raise ValueError(
            f"Expected {len(expected_years)} completed runs, found {len(records)} in {path}."
        )
    return [records[run] for run in range(1, len(expected_years) + 1)]


def objective_values(
    mean_yield, total_n, objective, budget, yield_reference=None, loss_pct=None
):
    """All DE scores are maximized; threshold feasibility uses the multi-year mean."""
    weighted_score = 0.5 * mean_yield / 13000.0 - 0.5 * total_n / 300.0
    required_yield = None
    feasible = None
    shortfall = None
    if objective == "weighted":
        score = weighted_score
    elif objective == "pareto":
        # Used for diagnostics only. Pareto selection never ranks this scalar.
        score = weighted_score
    elif objective == "yield":
        score = mean_yield
    elif objective == "threshold":
        if (
            yield_reference is None
            or not math.isfinite(yield_reference)
            or yield_reference <= 0
        ):
            raise ValueError(
                "Threshold optimization requires a positive, finite yield reference."
            )
        if loss_pct is None or not math.isfinite(loss_pct) or not 0 <= loss_pct < 100:
            raise ValueError("Yield-loss percentages must be finite and in [0,100).")
        required_yield = (1.0 - loss_pct / 100.0) * yield_reference
        shortfall = max(0.0, required_yield - mean_yield)
        feasible = mean_yield >= required_yield - 1e-9
        # Feasible scores range from -budget to -20. Every infeasible score is
        # below -budget-1; smaller shortfalls are preferred among infeasible trials.
        # This avoids the flat -infinity penalty that gives no search guidance.
        score = (
            -float(total_n)
            if feasible
            else -(budget + 1.0) - shortfall / required_yield
        )
    else:
        raise ValueError(f"Unknown objective: {objective}")
    return {
        "objective_mode": objective,
        "score": float(score),
        "weighted_score": float(weighted_score),
        "yield_reference": yield_reference if objective == "threshold" else None,
        "yield_loss_pct": loss_pct if objective == "threshold" else None,
        "required_mean_yield": required_yield,
        "meets_yield_threshold": feasible,
        "yield_shortfall": shortfall,
    }


def selection_key(result):
    """Within feasible threshold schedules: least N, then highest mean yield."""
    if result["objective_mode"] == "threshold":
        return result["score"], result["mean_yield"]
    return (result["score"],)


def pareto_dominates(a, b):
    """Maximize mean yield, minimize total planned N."""
    return (
        a["mean_yield"] >= b["mean_yield"]
        and a["total_n"] <= b["total_n"]
        and (a["mean_yield"] > b["mean_yield"] or a["total_n"] < b["total_n"])
    )


def pareto_fronts(results):
    """Nondominated sorting, retaining indexes so duplicate vectors can be removed separately."""
    dominates = [[] for _ in results]
    dominated_by = [0] * len(results)
    fronts = [[]]
    for i, a in enumerate(results):
        for j, b in enumerate(results):
            if i == j:
                continue
            if pareto_dominates(a, b):
                dominates[i].append(j)
            elif pareto_dominates(b, a):
                dominated_by[i] += 1
        if dominated_by[i] == 0:
            fronts[0].append(i)
    while fronts[-1]:
        following = []
        for i in fronts[-1]:
            for j in dominates[i]:
                dominated_by[j] -= 1
                if dominated_by[j] == 0:
                    following.append(j)
        if following:
            fronts.append(following)
        else:
            break
    return fronts


def crowding_distances(results, front):
    """Spread the retained population across the yield/N trade-off."""
    distances = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: math.inf for i in front}
    for field in ("mean_yield", "total_n"):
        order = sorted(front, key=lambda i: results[i][field])
        lo, hi = results[order[0]][field], results[order[-1]][field]
        distances[order[0]] = distances[order[-1]] = math.inf
        if hi > lo:
            for position in range(1, len(order) - 1):
                distances[order[position]] += (
                    results[order[position + 1]][field]
                    - results[order[position - 1]][field]
                ) / (hi - lo)
    return distances


class MultiYearMaizeSimulator:
    def __init__(self, args, simulation_cache=None, weather_context=None):
        self.args = args
        self.years = resolve_years(
            args.years, args.weather_dir, getattr(args, "exclude_years", None)
        )
        self.weather_context = (
            weather_context
            if weather_context is not None
            else build_weather_context(args, self.years)
        )
        if tuple(self.weather_context["years"]) != tuple(self.years):
            raise ValueError(
                "Shared weather categories must use the same weather-year set as this optimization."
            )
        self.root = Path(args.dssat_root).expanduser().resolve()
        self.exe = (
            Path(args.exe).expanduser().resolve()
            if args.exe
            else self.root / "DSCSM048.EXE"
        )
        self.template_path = Path(args.template).resolve()
        self.weather_dir = Path(args.weather_dir).resolve()
        self.template = self.template_path.read_text(encoding="utf-8-sig")
        self.max_total_n = args.budget
        self.max_applications = 15
        self.max_n_per_application = 300
        self.min_n_per_application = 20
        self.fixed_total_n = getattr(args, "fixed_total_n", None)
        self.fixed_applications = getattr(args, "fixed_applications", None)
        if (self.fixed_total_n is None) != (self.fixed_applications is None):
            raise ValueError("Supply both --fixed-total-n and --fixed-applications.")
        if self.fixed_total_n is not None:
            if (
                args.mode not in ("optimize", "test", "prepare")
                or args.start_from_experiment
            ):
                raise ValueError(
                    "Fixed N uses individual runs without a threshold warm start."
                )
            if args.objective != "yield":
                raise ValueError(
                    "Use --objective yield for the fixed-N application comparison."
                )
            if not (
                1 <= self.fixed_applications <= min(15, args.max_doy - args.min_doy + 1)
                and 20 * self.fixed_applications
                <= self.fixed_total_n
                <= args.budget
                <= 300
            ):
                raise ValueError(
                    "Require 20 * applications <= fixed N <= budget <= 300, and 1-15 applications."
                )
        self.n_step = 1
        self.reference_yield = 13000.0
        self.objective_n_reference = 300.0
        self.dates = list(range(args.min_doy, args.max_doy + 1))
        self.rng = random.Random(args.seed)
        self.cache = {}
        # Shared across stages/seeds only within ONE experiment with fixed inputs.
        # Cache DSSAT outputs, not scores: each objective is computed afresh.
        self.simulation_cache = {} if simulation_cache is None else simulation_cache
        self.evaluation_calls = 0
        self.current_generation = 0
        self.batch_calls = 0
        self.cache_hits = 0
        self.batch_seconds = 0.0
        self.best_score = -math.inf
        self.best_result = None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if len(self.years) == 1:
            years_label = str(self.years[0])
        else:
            years_label = f"{self.years[0]}-{self.years[-1]}_{len(self.years)}yrs"
        if args.mode == "optimize":
            objective_label = args.objective
            if args.objective == "threshold":
                objective_label += f"_loss{args.yield_loss_pct:g}pct"
            run_name = (
                f"optimize_{objective_label}_seed{args.seed}_{years_label}"
                f"_pop{args.population}_gen{args.generations}"
                f"_budget{args.budget}_{timestamp}"
            )
        else:
            run_name = f"{args.mode}_{years_label}_{timestamp}"
        self.output_dir = Path(args.output_dir).resolve() / run_name
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"DSSAT runtime not found: {self.root}. Set --dssat-root."
            )
        if (
            not 20 <= self.max_total_n <= 300
            or not 1 <= args.min_doy <= args.max_doy <= 365
        ):
            raise ValueError(
                "Use budget 20-300 kg/ha and a valid within-year DOY window."
            )
        if args.timeout <= 0:
            raise ValueError("--timeout must be positive (seconds per complete batch).")
        if args.mode != "prepare" and not self.exe.is_file():
            raise FileNotFoundError(
                f"DSSAT executable not found: {self.exe}. Set --exe."
            )
        # Validate the template and selected data before starting any simulation.
        self.weather_sources = {}
        for year in self.years:
            render_experiment(
                self.template, year, [(args.min_doy, 20)], args.daily_outputs
            )
            source = self.weather_dir / f"UKLE{year % 100:02d}01.WTH"
            # DSSAT searches cwd before the experiment directory. Detect shadowing.
            shadow = self.root / source.name
            if shadow.exists() and digest(shadow) != digest(source):
                raise ValueError(f"Conflicting weather file in DSSAT cwd: {shadow}")
            self.weather_sources[year] = source
        objective_values(
            0.0,
            self.max_total_n,
            args.objective,
            self.max_total_n,
            args.yield_reference,
            args.yield_loss_pct,
        )
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.inputs_dir = self.root / ("MY" + uuid.uuid4().hex[:6].upper())
        self.inputs_dir.mkdir(exist_ok=False)
        self.batch_path = self.root / (self.inputs_dir.name + ".v48")
        for source in self.weather_sources.values():
            shutil.copy2(source, self.inputs_dir / source.name)
        self.experiments = {
            year: self.inputs_dir / f"UKLE{year % 100:02d}02.MZX" for year in self.years
        }
        self.command = [str(self.exe)]
        if not args.omit_model:
            self.command.append("MZCER048")
        self.command.extend(["B", self.batch_path.name])
        self.write_batch_file()
        metadata = {
            "arguments": vars(args),
            "weather_years": self.years,
            "weather_classification": self.weather_context["definitions"],
            "objective": {
                "weighted": "maximize mean(0.5 * HARWT / 13000 - 0.5 * planned_N / 300)",
                "yield": "maximize mean HARWT, subject to the planned nitrogen cap",
                "threshold": "maximize -planned_N among schedules meeting the shared mean-yield threshold; infeasible trials ranked by yield shortfall",
                "pareto": "maximize mean HARWT and minimize planned N using nondominated sorting and crowding; score is diagnostic only",
            }[args.objective],
            "yield_reference": args.yield_reference,
            "yield_loss_pct": args.yield_loss_pct,
            "required_mean_yield": (
                (1 - args.yield_loss_pct / 100) * args.yield_reference
                if args.objective == "threshold"
                else None
            ),
            "yield_field": "Summary.OUT HWAH (console HARWT)",
            "date_policy": "same DOY, including leap years",
            "initial_conditions": "independent reset from the template for every year",
            "dssat_command": self.command,
            "dssat_working_directory": str(self.root),
            "input_directory": str(self.inputs_dir),
            "template_sha256": digest(self.template_path),
            "weather_sha256": {
                str(y): digest(p) for y, p in self.weather_sources.items()
            },
            "script_sha256": digest(__file__),
            "executable_sha256": digest(self.exe) if self.exe.is_file() else None,
        }
        (self.output_dir / "run_config.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        self.run_metadata = metadata
        save_weather_inventory(self.output_dir / "weather", self.weather_context)
        write_csv(
            self.output_dir / "batch_manifest.csv",
            [
                {
                    "run": i,
                    "weather_year": y,
                    "experiment_file": str(p),
                    "weather_file": str(self.weather_sources[y]),
                }
                for i, (y, p) in enumerate(self.experiments.items(), 1)
            ],
        )

    def validate_schedule(self, schedule):
        if self.fixed_total_n is not None:
            if (
                len(schedule) != self.fixed_applications
                or sum(n for _, n in schedule) != self.fixed_total_n
            ):
                raise ValueError(
                    "Schedule must have the exact fixed N total and application count."
                )
        if not 1 <= len(schedule) <= min(self.max_applications, len(self.dates)):
            raise ValueError("Schedule must have 1-15 applications within the window.")
        if len({d for d, _ in schedule}) != len(schedule):
            raise ValueError("Duplicate application dates.")
        if sum(n for _, n in schedule) > self.max_total_n:
            raise ValueError("Schedule exceeds the maximum N budget.")
        for doy, amount in schedule:
            if (
                doy not in self.dates
                or int(amount) != amount
                or not 20 <= amount <= 300
            ):
                raise ValueError(
                    "Use DOY (not YYDDD), and integer amounts from 20 to 300 kg N/ha."
                )

    def write_batch_file(self):
        # Official DSSAT 4.8 batch format: 92-column FILEX followed by five I7 values.
        rows = [
            "$BATCH(MAIZE)",
            "!",
            "@FILEX".ljust(94) + "TRTNO     RP     SQ     OP     CO",
        ]
        for path in self.experiments.values():
            relative = str(path.relative_to(self.root))
            if len(relative) > 92:
                raise ValueError(
                    "Batch experiment path exceeds DSSAT's 92-column limit."
                )
            rows.append(f"{relative:<92}{1:7d}{1:7d}{0:7d}{1:7d}{0:7d}")
        self.batch_path.write_text("\n".join(rows) + "\n", encoding="ascii")

    def write_experiments(self, schedule):
        self.validate_schedule(schedule)
        for year, path in self.experiments.items():
            path.write_text(
                render_experiment(
                    self.template, year, schedule, self.args.daily_outputs
                ),
                encoding="ascii",
            )

    def clear_outputs(self):
        # Only remove the files read to decide whether THIS batch succeeded.
        for path in self.root.iterdir():
            if path.is_file() and path.name.upper() in {
                "SUMMARY.OUT",
                "ERROR.OUT",
                "WARNING.OUT",
            }:
                path.unlink()

    def find_output(self, name):
        matches = [
            p
            for p in self.root.iterdir()
            if p.is_file() and p.name.upper() == name.upper()
        ]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous case variants of {name} in {self.root}.")
        return matches[0] if matches else None

    def run_dssat(self):
        self.clear_outputs()
        started = time.perf_counter()
        self.batch_calls += 1
        log_path = self.output_dir / "last_dssat.log"
        with log_path.open("w", encoding="utf-8") as log:
            try:
                completed = subprocess.run(
                    self.command,
                    cwd=self.root,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=self.args.timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"DSSAT batch timed out. See {log_path}") from exc
        self.batch_seconds += time.perf_counter() - started
        errors = self.find_output("ERROR.OUT")
        if completed.returncode != 0 or (errors and errors.stat().st_size > 0):
            if errors:
                shutil.copy2(errors, self.output_dir / "ERROR.OUT")
            raise RuntimeError(
                f"DSSAT failed (return code {completed.returncode}). See {log_path}"
            )
        summary = self.find_output("Summary.OUT")
        if summary is None:
            raise RuntimeError(f"DSSAT produced no Summary.OUT. See {log_path}")
        return read_summary(summary, self.years)

    def evaluate_candidate(self, schedule, force=False):
        schedule = list(schedule)
        self.validate_schedule(schedule)
        schedule = sorted((int(d), int(n)) for d, n in schedule)
        key = tuple(schedule)
        if not force and key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        from_shared_cache = not force and key in self.simulation_cache
        if from_shared_cache:
            self.cache_hits += 1
            yearly = copy.deepcopy(self.simulation_cache[key])
        else:
            self.write_experiments(schedule)
            yearly = self.run_dssat()
            self.simulation_cache[key] = copy.deepcopy(yearly)
        total_n = sum(n for _, n in schedule)
        for row in yearly:
            row.update(self.weather_context["by_year"][row["weather_year"]])
            row["weighted_year_score"] = (
                0.5 * row["HARWT"] / self.reference_yield
                - 0.5 * total_n / self.objective_n_reference
            )
            row["year_score"] = (
                row["weighted_year_score"]
                if self.args.objective == "weighted"
                else row["HARWT"] if self.args.objective == "yield" else None
            )
        yields = [row["HARWT"] for row in yearly]
        result = {
            "schedule_doy": schedule,
            "total_n": total_n,
            "num_applications": len(schedule),
            "mean_yield": float(np.mean(yields)),
            "std_yield_across_weather_years": (
                float(np.std(yields, ddof=1)) if len(yields) > 1 else None
            ),
            "min_yield": min(yields),
            "max_yield": max(yields),
            **objective_values(
                float(np.mean(yields)),
                total_n,
                self.args.objective,
                self.max_total_n,
                self.args.yield_reference,
                self.args.yield_loss_pct,
            ),
            "per_year": yearly,
        }
        self.evaluation_calls += 1
        evaluation_id = self.evaluation_calls
        write_csv(
            self.output_dir / "candidate_results.csv",
            [
                {
                    "evaluation_id": evaluation_id,
                    "generation": self.current_generation,
                    "from_shared_cache": from_shared_cache,
                    "verification_rerun": force,
                    **{
                        k: json.dumps(v) if k == "schedule_doy" else v
                        for k, v in result.items()
                        if k != "per_year"
                    },
                }
            ],
            append=True,
        )
        write_csv(
            self.output_dir / "yearly_results.csv",
            [
                {"evaluation_id": evaluation_id, "planned_n": total_n, **row}
                for row in yearly
            ],
            append=True,
        )
        self.cache[key] = result
        if self.args.objective != "pareto" and (
            self.best_result is None
            or selection_key(result) > selection_key(self.best_result)
        ):
            self.best_score = result["score"]
            self.best_result = result
            self.save_best(result)
        status = (
            f" | meets threshold: {result['meets_yield_threshold']}"
            if self.args.objective == "threshold"
            else ""
        )
        print(
            f"Candidate {evaluation_id}: {len(self.years)} years, mean yield {result['mean_yield']:.1f}, "
            f"N {total_n}, score {result['score']:.6f}{status}"
            f" | {'reused DSSAT outputs' if from_shared_cache else 'DSSAT batch ' + str(self.batch_calls)}",
            flush=True,
        )
        return result

    def save_best(self, result):
        path = self.output_dir / "best.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(path)
        write_csv(self.output_dir / "best_by_year.csv", result["per_year"])

    def archive_current_outputs(self):
        destination = self.output_dir / "best_dssat"
        destination.mkdir(exist_ok=True)
        for name in ["Summary.OUT", "WARNING.OUT"]:
            source = self.find_output(name)
            if source:
                shutil.copy2(source, destination / source.name)
        shutil.copy2(self.batch_path, destination / self.batch_path.name)
        shutil.copytree(
            self.inputs_dir, destination / self.inputs_dir.name, dirs_exist_ok=True
        )
        shutil.copy2(self.output_dir / "last_dssat.log", destination / "dssat.log")

    def generate_random_vector(self):
        if self.fixed_total_n is not None:
            vector = np.zeros(len(self.dates), dtype=float)
            for idx in self.rng.sample(range(len(vector)), self.fixed_applications):
                vector[idx] = self.rng.uniform(20, 300)
            return self.repair_vector(vector)
        vector = np.zeros(len(self.dates), dtype=float)
        num_apps = self.rng.randint(1, min(self.max_applications, len(self.dates)))
        remaining = self.max_total_n
        for index in self.rng.sample(range(len(vector)), num_apps):
            if remaining < self.min_n_per_application:
                break
            amount = self.rng.randint(
                self.min_n_per_application, min(remaining, self.max_n_per_application)
            )
            vector[index] = amount
            remaining -= amount
        return vector

    def repair_vector(self, vector):
        if self.fixed_total_n is not None:
            weights = np.maximum(np.asarray(vector, dtype=float), 0)
            active = list(np.flatnonzero(weights >= 20))
            active = sorted(active, key=lambda i: weights[i], reverse=True)[
                : self.fixed_applications
            ]
            missing = self.fixed_applications - len(active)
            if missing:
                active += self.rng.sample(
                    [i for i in range(len(weights)) if i not in active], missing
                )
            # Reserve the minimum per application, then distribute remaining N
            # using integer largest remainders; preserves exactly N and k.
            w = np.array([max(1.0, weights[i] - 20) for i in active])
            shares = w / w.sum() * (self.fixed_total_n - 20 * self.fixed_applications)
            extras = np.floor(shares).astype(int)
            remaining = (
                self.fixed_total_n - 20 * self.fixed_applications - int(extras.sum())
            )
            order = np.argsort(-(shares - extras), kind="stable")
            extras[order[:remaining]] += 1
            repaired = np.zeros(len(weights), dtype=float)
            repaired[active] = 20 + extras
            return repaired
        vector = np.round(
            np.clip(np.asarray(vector, dtype=float), 0, self.max_n_per_application)
        )
        vector[(vector > 0) & (vector < self.min_n_per_application)] = 0
        active = np.flatnonzero(vector)
        if len(active) > self.max_applications:
            keep = active[np.argsort(vector[active])[-self.max_applications :]]
            mask = np.zeros(len(vector), dtype=bool)
            mask[keep] = True
            vector[~mask] = 0
        if vector.sum() > self.max_total_n:
            vector = np.floor(vector * self.max_total_n / vector.sum())
            vector[(vector > 0) & (vector < self.min_n_per_application)] = 0
        if not np.any(vector):
            vector[self.rng.randrange(len(vector))] = self.min_n_per_application
        return vector

    def vector_to_schedule(self, vector):
        return [
            (d, int(n))
            for d, n in zip(self.dates, vector)
            if n >= self.min_n_per_application
        ]

    def schedule_to_vector(self, schedule):
        self.validate_schedule(schedule)
        vector = np.zeros(len(self.dates), dtype=float)
        for day, amount in schedule:
            vector[day - self.args.min_doy] = amount
        return vector

    def evolutionary_search(self, warm_start_schedules=()):
        args = self.args
        if (
            args.population < 4
            or args.generations < 1
            or not 0 <= args.CR <= 1
            or not 0 < args.F <= 2
        ):
            raise ValueError(
                "Use population >=4, generations >=1, CR in [0,1], F in (0,2]."
            )
        if args.objective == "pareto":
            return self.pareto_search(warm_start_schedules)
        population = np.array(
            [self.generate_random_vector() for _ in range(args.population)]
        )
        for index, schedule in enumerate(warm_start_schedules):
            if index >= args.population:
                break
            population[index] = self.schedule_to_vector(schedule)
        # Evaluate parents ONCE; retained parents keep their known fitness.
        results = [
            self.evaluate_candidate(self.vector_to_schedule(v)) for v in population
        ]
        best = max(results, key=selection_key)
        self.log_generation(0, best)
        for generation in range(1, args.generations + 1):
            self.current_generation = generation
            order = sorted(
                range(len(results)),
                key=lambda i: selection_key(results[i]),
                reverse=True,
            )
            population = population[order]
            results = [results[i] for i in order]
            next_population = population.copy()
            next_results = list(results)
            for i, parent in enumerate(population):
                others = [j for j in range(args.population) if j != i]
                a, b = self.rng.sample(others, 2)
                mutant = self.repair_vector(
                    parent
                    + args.F * (population[0] - parent + population[a] - population[b])
                )
                forced = self.rng.randrange(len(parent))
                trial = self.repair_vector(
                    np.array(
                        [
                            (
                                mutant[j]
                                if self.rng.random() < args.CR or j == forced
                                else parent[j]
                            )
                            for j in range(len(parent))
                        ]
                    )
                )
                trial_result = self.evaluate_candidate(self.vector_to_schedule(trial))
                if selection_key(trial_result) >= selection_key(results[i]):
                    next_population[i] = trial
                    next_results[i] = trial_result
            population, results = next_population, next_results
            best = max(results, key=selection_key)
            self.log_generation(generation, best)
            print(
                f"Generation {generation}/{args.generations}: best score {best['score']:.6f}; "
                f"cache hits {self.cache_hits}",
                flush=True,
            )
        # Bypass cache so raw DSSAT files actually belong to the selected schedule.
        verified = self.evaluate_candidate(best["schedule_doy"], force=True)
        if not math.isclose(verified["score"], best["score"], rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(
                "Best schedule rerun changed its score. Check DSSAT inputs/settings."
            )
        if any(
            not math.isclose(a["HARWT"], b["HARWT"], rel_tol=0, abs_tol=1e-6)
            for a, b in zip(verified["per_year"], best["per_year"])
        ):
            raise RuntimeError(
                "Best schedule rerun changed its yearly yields. Check DSSAT inputs/settings."
            )
        if args.objective == "threshold" and not verified["meets_yield_threshold"]:
            raise RuntimeError(
                "No acceptable schedule found; the saved checkpoint is infeasible."
            )
        self.save_best(verified)
        self.archive_current_outputs()
        return verified

    def pareto_search(self, warm_start_schedules=()):
        """DE trials with nondominated sorting, crowding, and an external archive."""
        args = self.args
        population = np.array(
            [self.generate_random_vector() for _ in range(args.population)]
        )
        for index, schedule in enumerate(warm_start_schedules):
            if index >= args.population:
                break
            population[index] = self.schedule_to_vector(schedule)
        results = [
            self.evaluate_candidate(self.vector_to_schedule(v)) for v in population
        ]
        archive = {}

        def update_archive(generation, evaluated):
            for result in evaluated:
                key = tuple(map(tuple, result["schedule_doy"]))
                archive[key] = result
            frontier = pareto_fronts(list(archive.values()))[0]
            values = list(archive.values())
            archive.clear()
            for index in frontier:
                result = values[index]
                archive[tuple(map(tuple, result["schedule_doy"]))] = result
            records = [
                {
                    "generation": generation,
                    "mean_yield_kg_ha": r["mean_yield"],
                    "total_n_kg_ha": r["total_n"],
                    "applications": r["num_applications"],
                    "schedule_doy": json.dumps(r["schedule_doy"]),
                }
                for r in archive.values()
            ]
            write_csv(self.output_dir / "pareto_archive.csv", records)
            write_csv(self.output_dir / "pareto_history.csv", records, append=True)
            return records

        update_archive(0, results)
        for generation in range(1, args.generations + 1):
            self.current_generation = generation
            candidates = []
            for i, parent in enumerate(population):
                a, b, c = self.rng.sample(
                    [j for j in range(len(population)) if j != i], 3
                )
                mutant = self.repair_vector(
                    population[a] + args.F * (population[b] - population[c])
                )
                forced = self.rng.randrange(len(parent))
                trial = self.repair_vector(
                    np.array(
                        [
                            (
                                mutant[j]
                                if self.rng.random() < args.CR or j == forced
                                else parent[j]
                            )
                            for j in range(len(parent))
                        ]
                    )
                )
                candidates.append(trial)
            trial_results = [
                self.evaluate_candidate(self.vector_to_schedule(v)) for v in candidates
            ]
            # Remove identical schedules before environmental selection.
            unique = {}
            for vector, result in zip(
                list(population) + candidates, results + trial_results
            ):
                unique[tuple(map(tuple, result["schedule_doy"]))] = (vector, result)
            entries = list(unique.values())
            combined_results = [entry[1] for entry in entries]
            selected = []
            for front in pareto_fronts(combined_results):
                distances = crowding_distances(combined_results, front)
                front.sort(key=lambda i: distances[i], reverse=True)
                selected.extend(front[: args.population - len(selected)])
                if len(selected) >= args.population:
                    break
            # Keep population size stable even if repair collapses many vectors.
            next_pairs = [entries[i] for i in selected]
            while len(next_pairs) < args.population:
                vector = self.generate_random_vector()
                next_pairs.append(
                    (vector, self.evaluate_candidate(self.vector_to_schedule(vector)))
                )
            population = np.array([vector for vector, _ in next_pairs])
            results = [result for _, result in next_pairs]
            records = update_archive(generation, trial_results + results)
            print(
                f"Generation {generation}/{args.generations}: {len(records)} Pareto schedules; "
                f"cache hits {self.cache_hits}",
                flush=True,
            )
        # A representative exists for existing best.json and DSSAT output conventions.
        # Researchers choose their final schedule from pareto_archive.csv later.
        representative = max(
            archive.values(), key=lambda r: (r["mean_yield"], -r["total_n"])
        )
        verified = self.evaluate_candidate(representative["schedule_doy"], force=True)
        if any(
            not math.isclose(a["HARWT"], b["HARWT"], rel_tol=0, abs_tol=1e-6)
            for a, b in zip(verified["per_year"], representative["per_year"])
        ):
            raise RuntimeError(
                "Pareto representative changed its yearly yields on verification."
            )
        self.save_best(verified)
        self.archive_current_outputs()
        return verified

    def log_generation(self, generation, best):
        write_csv(
            self.output_dir / "convergence.csv",
            [
                {
                    "generation": generation,
                    "best_score": best["score"],
                    "best_mean_yield": best["mean_yield"],
                    "best_total_n": best["total_n"],
                    "best_num_applications": best["num_applications"],
                    "best_meets_yield_threshold": best["meets_yield_threshold"],
                    "required_mean_yield": best["required_mean_yield"],
                    "best_yield_shortfall": best["yield_shortfall"],
                    "dssat_batches": self.batch_calls,
                    "single_year_simulations": self.batch_calls * len(self.years),
                    "cache_hits": self.cache_hits,
                }
            ],
            append=True,
        )


def plotting_backend():
    """Check plotting availability before starting an expensive simulation."""
    try:
        import matplotlib

        matplotlib.use(
            "Agg"
        )  # Save files without opening windows, including on clusters.
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "Automatic plots need matplotlib. Run: python -m pip install matplotlib\n"
            "Or add --no-plots to run without figures."
        ) from exc
    return plt


def save_visualizations(simulator, result, plt):
    """Write figures for this completed run only; never launch more DSSAT runs."""
    folder = simulator.output_dir / "plots"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    def save(fig, name):
        try:
            for extension in ("png",):
                buffer = io.BytesIO()
                fig.savefig(buffer, format=extension, dpi=300, bbox_inches="tight")
                data = buffer.getvalue()
                if not data:
                    raise RuntimeError(f"Empty figure: {name}.{extension}")
                (folder / f"{name}.{extension}").write_bytes(data)
        finally:
            plt.close(fig)

    def rows(name):
        with (simulator.output_dir / name).open(
            newline="", encoding="utf-8-sig"
        ) as handle:
            return list(csv.DictReader(handle))

    yearly = sorted(result["per_year"], key=lambda row: row["weather_year"])
    years = [row["weather_year"] for row in yearly]
    yields = [row["HARWT"] for row in yearly]
    mode_label = (
        "Selected schedule" if simulator.args.mode == "optimize" else "Tested schedule"
    )
    score_label = {
        "weighted": "Weighted objective (higher is better)",
        "yield": "Mean yield (kg/ha)",
        "threshold": "Selection score (acceptable schedules: -N)",
        "pareto": "Weighted diagnostic score (not used for Pareto selection)",
    }[simulator.args.objective]
    fig, ax = plt.subplots(
        figsize=(max(8, len(years) * 0.35), 4.8), layout="constrained"
    )
    ax.bar(range(len(years)), yields, color="#277da8")
    ax.set_xticks(range(len(years)), years, rotation=45 if len(years) > 10 else 0)
    ax.set(
        xlabel="Weather year",
        ylabel="Simulated grain yield (kg/ha)",
        ylim=(0, None),
        title=f"{mode_label}: yield across weather years\n"
        f"Planned N: {result['total_n']} kg/ha | Objective: {result['score']:.6f}",
    )
    save(fig, "yield_by_year")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    dates = [day for day, amount in result["schedule_doy"]]
    amounts = [amount for day, amount in result["schedule_doy"]]
    ax.vlines(dates, 0, amounts, color="#277da8", linewidth=2)
    ax.scatter(dates, amounts, color="#277da8", s=65, zorder=3)
    ax.set(
        xlabel="Day of year (same schedule in every year)",
        ylabel="Nitrogen per application (kg N/ha)",
        title=f"{mode_label}: fertilizer timing and amount",
        xlim=(simulator.args.min_doy - 3, simulator.args.max_doy + 3),
        ylim=(0, max(amounts, default=1) * 1.25),
    )
    save(fig, "fertilizer_schedule")
    std = result["std_yield_across_weather_years"]
    summary = {
        "mode": simulator.args.mode,
        "objective_mode": simulator.args.objective,
        "yield_reference_kg_ha": result["yield_reference"],
        "allowed_mean_yield_loss_pct": result["yield_loss_pct"],
        "required_mean_yield_kg_ha": result["required_mean_yield"],
        "meets_yield_threshold": result["meets_yield_threshold"],
        "seed": simulator.args.seed if simulator.args.mode == "optimize" else "",
        "weather_years": ", ".join(map(str, years)),
        "max_n_budget_kg_ha": simulator.args.budget,
        "planned_n_kg_ha": result["total_n"],
        "applications": result["num_applications"],
        "mean_yield_kg_ha": result["mean_yield"],
        "yield_sd_across_weather_years_kg_ha": std if std is not None else "",
        "minimum_year_yield_kg_ha": min(yields),
        "maximum_year_yield_kg_ha": max(yields),
        "aggregate_objective": result["score"],
        "schedule_doy_kg_n_ha": ", ".join(
            f"{d}:{n}" for d, n in result["schedule_doy"]
        ),
    }
    write_csv(folder / "run_summary.csv", [summary])
    table_rows = [
        ["Weather years evaluated", str(len(years))],
        ["Maximum nitrogen budget (kg N/ha)", str(simulator.args.budget)],
        ["Total planned nitrogen (kg N/ha)", str(result["total_n"])],
        ["Number of applications", str(result["num_applications"])],
        ["Mean yield across years (kg/ha)", f"{result['mean_yield']:,.1f}"],
        [
            "Yield SD across weather years (kg/ha)",
            f"{std:,.1f}" if std is not None else "Not available: one year",
        ],
        ["Lowest yearly yield (kg/ha)", f"{min(yields):,.1f}"],
        ["Highest yearly yield (kg/ha)", f"{max(yields):,.1f}"],
        ["Aggregate objective (higher is better)", f"{result['score']:.6f}"],
    ]
    if simulator.args.objective == "threshold":
        table_rows.extend(
            [
                ["Allowed mean-yield loss", f"{result['yield_loss_pct']:g}%"],
                [
                    "Required mean yield (kg/ha)",
                    f"{result['required_mean_yield']:,.1f}",
                ],
                ["Meets mean-yield threshold", str(result["meets_yield_threshold"])],
            ]
        )
    fig, ax = plt.subplots(
        figsize=(9, 4.9 + 0.4 * max(0, len(table_rows) - 9)), layout="constrained"
    )
    ax.axis("off")
    table = ax.table(
        cellText=table_rows,
        colLabels=["Measure", "Result"],
        colWidths=[0.68, 0.32],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d5dce2")
        if row == 0:
            cell.set_facecolor("#193d56")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#eef4f8")
    label = (
        f" | Optimizer seed {simulator.args.seed}"
        if simulator.args.mode == "optimize"
        else ""
    )
    ax.set_title(f"{mode_label}: results summary{label}", pad=15, fontweight="bold")
    save(fig, "results_table")
    if simulator.args.mode == "optimize":
        history = rows("convergence.csv")
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        ax.plot(
            [int(row["generation"]) for row in history],
            [float(row["best_score"]) for row in history],
            color="#277da8",
            linewidth=2,
        )
        ax.set(
            xlabel="Generation (0 = initial population)",
            ylabel=score_label,
            title=f"Optimization progress | Seed {simulator.args.seed}",
        )
        save(fig, "convergence")
        unique = {}
        for row in rows("candidate_results.csv"):
            key = json.dumps(json.loads(row["schedule_doy"]))
            unique.setdefault(key, row)
        candidates = list(unique.values())
        # Evaluation order is available even when cached trials do not launch DSSAT.
        # The final forced verification is already represented by an earlier row.
        candidates.sort(key=lambda row: int(row["evaluation_id"]))
        evaluation_ids = [int(row["evaluation_id"]) for row in candidates]
        counts = [int(row["num_applications"]) for row in candidates]
        scores = [float(row["score"]) for row in candidates]
        best_counts = []
        best_score = float("-inf")
        best_count = None
        best_key = None
        for row, count, score in zip(candidates, counts, scores):
            key = (
                (score, float(row["mean_yield"]))
                if simulator.args.objective == "threshold"
                else (score,)
            )
            if best_key is None or key > best_key:
                best_key, best_count = key, count
            best_counts.append(best_count)
        fig, (ax, ax2) = plt.subplots(
            2, 1, figsize=(9, 7), layout="constrained", height_ratios=[2, 1]
        )
        ax.scatter(
            evaluation_ids,
            counts,
            color="#9abed1",
            s=18,
            alpha=0.65,
            label="Evaluated candidate",
        )
        ax.step(
            evaluation_ids,
            best_counts,
            where="post",
            color="#d56836",
            linewidth=2.2,
            label="Application count of best-scoring schedule so far",
        )
        ax.set(
            xlabel="Unique schedule evaluation (includes reused simulations)",
            ylabel="Number of applications",
            title=f"Application counts during optimization | Seed {simulator.args.seed}",
        )
        ax.set_yticks(range(1, max(counts) + 1))
        ax.legend(loc="upper right")
        values = {count: counts.count(count) for count in sorted(set(counts))}
        ax2.bar(list(values), list(values.values()), color="#277da8")
        ax2.set(
            xlabel="Number of applications in candidate schedule",
            ylabel="Candidates per count",
        )
        ax2.set_xticks(list(values))
        save(fig, "application_counts_during_search")
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        points = ax.scatter(
            [float(row["total_n"]) for row in candidates],
            [float(row["mean_yield"]) for row in candidates],
            c=[float(row["score"]) for row in candidates],
            cmap="viridis",
            s=25,
            alpha=0.7,
        )
        ax.scatter(
            result["total_n"],
            result["mean_yield"],
            marker="*",
            s=230,
            color="#ff8b38",
            edgecolors="black",
            label="Selected schedule",
            zorder=5,
        )
        fig.colorbar(points, ax=ax, label=score_label)
        if result["required_mean_yield"] is not None:
            ax.axhline(
                result["required_mean_yield"],
                color="black",
                linestyle="--",
                label=f"Required mean yield ({100 - result['yield_loss_pct']:g}% of reference)",
            )
        ax.set(
            xlabel="Total planned nitrogen (kg N/ha)",
            ylabel="Mean yield across weather years (kg/ha)",
            title="Yield and nitrogen among evaluated schedules",
        )
        ax.legend()
        save(fig, "yield_vs_planned_n")
    (folder / "README.txt").write_text(
        "Figures describe this completed run only. Source data are in the parent results folder.\n"
        "PNG: presentation images. PDF: vector figures. run_summary.csv: table for Excel.\n"
        "Nitrogen is the planned schedule total, not the maximum budget or necessarily DSSAT-reported N applied.\n"
        "Yield SD is across weather years, not across optimizer seeds; it is unavailable for one weather year.\n"
        "An optimized schedule is the best found in this run, not a proven global optimum.\n"
        "Optimization years were used during the search; these figures do not establish held-out performance.\n"
        "The sampled-schedule scatter varies timing and amount; it is not a controlled nitrogen-response curve.\n"
        "Application-count plot shows unique schedules in search order, including outputs reused from earlier stages or seeds.\n"
        "A flat best-application-count line does not imply the objective has converged; compare the score plot.\n"
        "Application counts are sampled unevenly; compare fixed-count optimizations before drawing agronomic conclusions.\n"
        "Multiple seeds and budget settings are needed for seed/budget comparison figures.\n",
        encoding="utf-8",
    )
    if simulator.args.objective == "threshold":
        with (folder / "README.txt").open("a", encoding="utf-8") as handle:
            handle.write(
                "Threshold applies to the multi-year mean, not each year's individual yield.\n"
                "Acceptable schedules are ranked by least planned N; exact N ties use higher mean yield.\n"
                "Selection score is -N for acceptable candidates; infeasible candidates receive lower scores ranked by yield shortfall.\n"
                "Threshold scores should not be compared with weighted-objective or yield-only scores.\n"
            )
    return folder


def save_weather_evaluation(folder, selected_runs, reference_result, context, plt=None):
    """Describe the SAME selected schedules by weather; no category-specific optimization."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_weather_inventory(folder, context, plt)
    reference_by_year = {
        int(row["weather_year"]): row["HARWT"] for row in reference_result["per_year"]
    }
    yearly_rows = []
    for run in selected_runs:
        result = run["result"]
        for observed in result["per_year"]:
            year = int(observed["weather_year"])
            if year not in context["by_year"] or year not in reference_by_year:
                raise ValueError(
                    f"Classification/reference data do not include saved weather year {year}."
                )
            reference_yield = reference_by_year[year]
            yearly_rows.append(
                {
                    "yield_loss_pct": run["yield_loss_pct"],
                    "seed": run["seed"],
                    "planned_n_kg_ha": result["total_n"],
                    "applications": result["num_applications"],
                    **observed,
                    **context["by_year"][year],
                    "reference_schedule_yield_this_year_kg_ha": reference_yield,
                    "paired_year_yield_retained_pct": (
                        100 * observed["HARWT"] / reference_yield
                        if reference_yield > 0
                        else None
                    ),
                }
            )
    write_csv(folder / "selected_schedule_yearly.csv", yearly_rows)
    grouped = []
    dimensions = {
        "rainfall_category": ("dry", "normal", "wet"),
        "temperature_category": ("cool", "typical", "hot"),
    }
    for run in selected_runs:
        run_rows = [
            row
            for row in yearly_rows
            if row["yield_loss_pct"] == run["yield_loss_pct"]
            and row["seed"] == run["seed"]
        ]
        for dimension, categories in dimensions.items():
            for category in categories:
                members = [row for row in run_rows if row[dimension] == category]
                yields = [row["HARWT"] for row in members]
                reference_yields = [
                    row["reference_schedule_yield_this_year_kg_ha"] for row in members
                ]
                leaching = [
                    row["TNLF"] for row in members if row.get("TNLF") is not None
                ]
                mean_yield = float(np.mean(yields)) if yields else None
                mean_reference = float(np.mean(reference_yields)) if yields else None
                grouped.append(
                    {
                        "yield_loss_pct": run["yield_loss_pct"],
                        "seed": run["seed"],
                        "category_dimension": dimension,
                        "weather_category": category,
                        "classification_year_count": sum(
                            row[dimension] == category for row in context["rows"]
                        ),
                        "n_evaluated_weather_years": len(members),
                        "evaluated_weather_years": ",".join(
                            str(row["weather_year"]) for row in members
                        ),
                        "planned_n_kg_ha": run["result"]["total_n"],
                        "mean_yield_kg_ha": mean_yield,
                        "yield_sd_across_weather_years_kg_ha": (
                            float(np.std(yields, ddof=1)) if len(yields) > 1 else None
                        ),
                        "minimum_year_yield_kg_ha": min(yields) if yields else None,
                        "mean_reference_schedule_yield_kg_ha": mean_reference,
                        "category_mean_yield_retained_pct": (
                            100 * mean_yield / mean_reference
                            if mean_reference is not None and mean_reference > 0
                            else None
                        ),
                        "mean_leached_n_kg_ha": (
                            float(np.mean(leaching)) if leaching else None
                        ),
                        "n_years_with_leaching_output": len(leaching),
                    }
                )
    write_csv(folder / "weather_category_summary.csv", grouped)
    # Choose one already-evaluated schedule per tolerance for clear category plots.
    # Keep every seed's outcomes in the CSVs, without pooling seeds as extra years.
    best_runs = []
    for pct in sorted({run["yield_loss_pct"] for run in selected_runs}):
        candidates = [run for run in selected_runs if run["yield_loss_pct"] == pct]
        best_runs.append(
            min(
                candidates,
                key=lambda run: (
                    run["result"]["total_n"],
                    -run["result"]["mean_yield"],
                    run["seed"],
                ),
            )
        )
    write_csv(
        folder / "selected_for_weather_plots.csv",
        [
            {
                "yield_loss_pct": run["yield_loss_pct"],
                "seed": run["seed"],
                "planned_n_kg_ha": run["result"]["total_n"],
                "mean_yield_kg_ha": run["result"]["mean_yield"],
                "schedule_doy": json.dumps(run["result"]["schedule_doy"]),
                "run_directory": run["run_directory"],
            }
            for run in best_runs
        ],
    )
    (folder / "README.txt").write_text(
        "Categories use fixed-window input weather, never yield or schedule-dependent DSSAT rainfall totals.\n"
        "Dry/normal/wet and cool/typical/hot are relative terciles of the classification-year set. Ties stay together.\n"
        "All selected schedules are evaluated on the same weather years. Categories describe results; the objective still uses the overall mean.\n"
        "CSV summaries retain each seed separately. Seeds are repeated optimizer searches, not additional independent weather years.\n"
        "The plotted schedule for each tolerance uses the least N among its reported seeds; N ties use higher mean yield.\n"
        "N is fixed for a selected schedule across weather categories. Leached N is NLCM/TNLF, not total N losses.\n"
        "Category mean yield retained is compared with the reference schedule on those SAME years, not the overall scalar yield reference.\n"
        "Group or individual-year yield retention can fall below the overall acceptance percentage; the constraint is on the overall mean.\n"
        "Weather scatter plots show associations, not isolated causal effects. Empty groups are blank, not zero-yield groups.\n",
        encoding="utf-8",
    )
    if plt is None:
        return folder
    n_panels = len(best_runs)
    all_yields = [row["HARWT"] for row in yearly_rows]
    yield_span = max(max(all_yields) - min(all_yields), 100.0)
    yield_limits = (
        max(0.0, min(all_yields) - 0.10 * yield_span),
        max(all_yields) + 0.15 * yield_span,
    )
    for dimension, categories in dimensions.items():
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=(max(6, 4 * n_panels), 4.8),
            sharey=True,
            squeeze=False,
            layout="constrained",
        )
        for ax, run in zip(axes.flat, best_runs):
            members = [
                row
                for row in yearly_rows
                if row["yield_loss_pct"] == run["yield_loss_pct"]
                and row["seed"] == run["seed"]
            ]
            data = [
                [row["HARWT"] for row in members if row[dimension] == category]
                for category in categories
            ]
            boxes = ax.boxplot(data, patch_artist=True, showfliers=False)
            palette = (
                ("#e0a56f", "#8fbca4", "#83afd0")
                if dimension == "rainfall_category"
                else ("#83afd0", "#8fbca4", "#e0a56f")
            )
            for box, color in zip(boxes["boxes"], palette):
                box.set_facecolor(color)
            for index, values in enumerate(data, 1):
                if values:
                    ax.scatter(
                        index + np.linspace(-0.12, 0.12, len(values)),
                        values,
                        color="#333333",
                        s=16,
                        alpha=0.65,
                        zorder=3,
                    )
            ax.set_xticks(
                range(1, 4),
                [
                    f"{category.title()}\n(n={len(values)})"
                    for category, values in zip(categories, data)
                ],
            )
            ax.set(
                title=f"{run['yield_loss_pct']:g}% allowed loss | Seed {run['seed']}\nN: {run['result']['total_n']} kg/ha",
                xlabel=(
                    "Rainfall category"
                    if dimension == "rainfall_category"
                    else "Temperature category"
                ),
                ylim=yield_limits,
            )
            ax.grid(axis="y", alpha=0.2)
        axes[0, 0].set_ylabel("Simulated grain yield (kg/ha)")
        fig.suptitle(
            "Selected schedules: yield distributions across weather years", fontsize=13
        )
        save_report_figure(fig, folder, f"yield_by_{dimension}", plt)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), layout="constrained")
    metrics = [
        ("weather_rain_mm", "Rainfall in fixed window (mm)"),
        ("weather_longest_dry_spell_days", "Longest dry spell in window (days)"),
        (
            "weather_hot_days",
            f"Days with TMAX ≥ {context['definitions']['hot_day_tmax_cutoff_c']:g} °C",
        ),
    ]
    for run, color in zip(
        best_runs, plt.cm.viridis(np.linspace(0.15, 0.85, len(best_runs)))
    ):
        members = [
            row
            for row in yearly_rows
            if row["yield_loss_pct"] == run["yield_loss_pct"]
            and row["seed"] == run["seed"]
        ]
        for ax, (metric, label) in zip(axes, metrics):
            ax.scatter(
                [row[metric] for row in members],
                [row["HARWT"] for row in members],
                color=color,
                s=30,
                alpha=0.7,
                label=f"{run['yield_loss_pct']:g}% loss (seed {run['seed']})",
            )
            ax.set(xlabel=label, ylabel="Grain yield (kg/ha)")
            ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Selected schedules: yield and weather conditions", fontsize=13)
    save_report_figure(fig, folder, "yield_vs_weather_metrics", plt)
    # Mixed conditions: dry/hot and wet/cool may differ despite the same rainfall label.
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(max(6, 4.1 * n_panels), 4.6),
        squeeze=False,
        layout="constrained",
    )
    for ax, run in zip(axes.flat, best_runs):
        members = [
            row
            for row in yearly_rows
            if row["yield_loss_pct"] == run["yield_loss_pct"]
            and row["seed"] == run["seed"]
        ]
        matrix = np.full((3, 3), np.nan)
        counts = np.zeros((3, 3), dtype=int)
        for i, rainfall in enumerate(dimensions["rainfall_category"]):
            for j, temperature in enumerate(dimensions["temperature_category"]):
                values = [
                    row["HARWT"]
                    for row in members
                    if row["rainfall_category"] == rainfall
                    and row["temperature_category"] == temperature
                ]
                counts[i, j] = len(values)
                if values:
                    matrix[i, j] = float(np.mean(values))
        im = ax.imshow(
            np.ma.masked_invalid(matrix),
            cmap="viridis",
            vmin=min(all_yields),
            vmax=(
                max(all_yields)
                if max(all_yields) > min(all_yields)
                else min(all_yields) + 1
            ),
        )
        for i in range(3):
            for j in range(3):
                text = (
                    f"{matrix[i,j]:,.0f}\nn={counts[i,j]}"
                    if counts[i, j]
                    else "No years"
                )
                color = (
                    "white"
                    if counts[i, j]
                    and matrix[i, j] < (min(all_yields) + max(all_yields)) / 2
                    else "black"
                )
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)
        ax.set_xticks(range(3), ["Cool", "Typical", "Hot"])
        ax.set_yticks(range(3), ["Dry", "Normal", "Wet"])
        ax.set(
            xlabel="Temperature category",
            ylabel="Rainfall category",
            title=f"{run['yield_loss_pct']:g}% loss | Seed {run['seed']}",
        )
    fig.colorbar(im, ax=list(axes.flat), label="Mean grain yield (kg/ha)", shrink=0.8)
    save_report_figure(fig, folder, "yield_by_rainfall_and_temperature", plt)
    return folder


def run_weather_inventory(args):
    context = build_weather_context(args)
    years = context["years"]
    label = f"{years[0]}-{years[-1]}_{len(years)}yrs"
    folder = Path(args.output_dir).resolve() / (
        f"weather_{label}_doy{args.weather_start_doy}-{args.weather_end_doy}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    save_weather_inventory(
        folder, context, None if args.no_plots else plotting_backend()
    )
    print(f"Weather years ({len(years)}): {list(years)}")
    print(f"Classification window: DOY {args.weather_start_doy}–{args.weather_end_doy}")
    print(
        "Rainfall category counts:",
        context["definitions"]["category_counts"]["rainfall"],
    )
    print(
        "Temperature category counts:",
        context["definitions"]["category_counts"]["temperature"],
    )
    print(f"Saved weather inventory: {folder}\nNo DSSAT simulations were run.")
    return folder


def saved_run_path(experiment_dir, stored_path, pattern):
    path = Path(stored_path)
    if (path / "best.json").is_file():
        return path
    matches = [
        path
        for path in Path(experiment_dir).glob(pattern)
        if (path / "best.json").is_file()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Cannot uniquely locate a saved run in {experiment_dir}: {pattern}"
        )
    return matches[0]


def report_saved_experiment(args):
    if not args.experiment_dir:
        raise ValueError(
            "--mode report requires --experiment-dir pointing to a saved threshold experiment."
        )
    root = Path(args.experiment_dir).expanduser().resolve()
    reference = json.loads((root / "yield_reference.json").read_text(encoding="utf-8"))
    context = build_weather_context(args)
    # Classification can use all historical years even when the saved experiment
    # evaluated only a subset. Verify unchanged weather for each evaluated year.
    for year in reference["weather_years"]:
        if year not in context["by_year"]:
            raise ValueError(
                f"--years must include saved experiment year {year}; use --years all."
            )
        expected = reference.get("inputs", {}).get("weather_sha256", {}).get(str(year))
        if (
            expected is None
            or context["definitions"]["weather_sha256"][str(year)] != expected
        ):
            raise ValueError(
                f"Weather for {year} does not match the saved experiment inputs."
            )
    reference_path = saved_run_path(
        root,
        reference["reference_run"],
        f"reference_runs/optimize_yield_seed{reference['reference_seed']}_*",
    )
    reference_result = json.loads(
        (reference_path / "best.json").read_text(encoding="utf-8")
    )
    with (root / "threshold_summary.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        summaries = list(csv.DictReader(handle))
    selected = []
    for row in summaries:
        pct, seed = float(row["yield_loss_pct"]), int(row["seed"])
        path = saved_run_path(
            root,
            row["run_directory"],
            f"loss_{pct:g}pct/optimize_threshold_loss{pct:g}pct_seed{seed}_*",
        )
        result = json.loads((path / "best.json").read_text(encoding="utf-8"))
        selected.append(
            {
                "yield_loss_pct": pct,
                "seed": seed,
                "result": result,
                "run_directory": str(path),
            }
        )
    if not selected:
        raise ValueError("No completed threshold runs found in threshold_summary.csv.")
    folder = root / (
        f"weather_report_doy{args.weather_start_doy}-{args.weather_end_doy}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    save_weather_evaluation(
        folder,
        selected,
        reference_result,
        context,
        None if args.no_plots else plotting_backend(),
    )
    seed_folder = save_seed_comparison(
        root, summaries, None if args.no_plots else plotting_backend()
    )
    print(f"Saved seed comparison: {seed_folder}")
    if not args.no_plots:
        report_search_experiment(args)
    print(
        f"Classification uses {len(context['years'])} weather years; saved schedules use {len(reference['weather_years'])} weather years."
    )
    print(f"Saved weather report: {folder}\nNo DSSAT simulations were rerun.")
    return folder


def make_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mode",
        choices=[
            "prepare",
            "test",
            "optimize",
            "threshold",
            "weather",
            "report",
            "search-report",
            "objective-report",
            "fixed-n-report",
        ],
        default="test",
    )
    parser.add_argument(
        "--fixed-total-n",
        type=int,
        default=None,
        help="Exact N applied in each schedule; use with --fixed-applications and --objective yield.",
    )
    parser.add_argument(
        "--fixed-applications",
        type=int,
        default=None,
        help="Exact number of applications in a fixed-N run.",
    )
    parser.add_argument(
        "--objective",
        choices=["weighted", "yield", "pareto"],
        default="weighted",
        help="Objective for an individual test/optimize run; threshold mode sets both stages automatically.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Threshold experiment seeds for both stages; defaults to --seed if omitted.",
    )
    parser.add_argument(
        "--yield-loss-pcts",
        nargs="+",
        type=float,
        default=[1.0, 3.0, 5.0],
        help="Allowed percentage reductions from ONE shared best-found mean yield.",
    )
    parser.add_argument(
        "--reference-population",
        type=int,
        default=None,
        help="Stage A population; defaults to --population.",
    )
    parser.add_argument(
        "--reference-generations",
        type=int,
        default=None,
        help="Stage A generations; defaults to --generations.",
    )
    parser.add_argument(
        "--reference-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Stage A seeds; defaults to the Stage B seed list.",
    )
    parser.add_argument(
        "--weather-start-doy",
        type=int,
        default=121,
        help="Fixed weather-classification window start (default: DOY 121).",
    )
    parser.add_argument(
        "--weather-end-doy",
        type=int,
        default=273,
        help="Fixed weather-classification window end (default: DOY 273).",
    )
    parser.add_argument(
        "--hot-day-threshold",
        type=float,
        default=30.0,
        help="Count days with TMAX >= this temperature in Celsius; diagnostic only.",
    )
    parser.add_argument(
        "--dry-day-rain-mm",
        type=float,
        default=1.0,
        help="Dry-day definition: rainfall below this many mm/day.",
    )
    parser.add_argument(
        "--experiment-dir",
        default=None,
        help="Saved threshold experiment to categorize in --mode report, without rerunning DSSAT.",
    )
    parser.add_argument(
        "--weighted-runs",
        nargs="*",
        default=[],
        help="Saved weighted optimize directories for --mode objective-report.",
    )
    parser.add_argument(
        "--pareto-runs",
        nargs="*",
        default=[],
        help="Saved Pareto optimize directories for --mode objective-report.",
    )
    parser.add_argument(
        "--start-from-experiment",
        default=None,
        help="Warm-start an optimize run from the saved threshold experiment's Stage A reference schedule.",
    )
    parser.set_defaults(yield_reference=None, yield_loss_pct=None)
    parser.add_argument(
        "--years",
        nargs="+",
        default=["2021", "2022", "2023"],
        help="Explicit years/ranges, or all to discover UKLEyy01.WTH files in --weather-dir.",
    )
    parser.add_argument(
        "--exclude-years",
        nargs="+",
        default=None,
        help="Explicit years/ranges to omit from --years, e.g. --years all --exclude-years 2025.",
    )
    parser.add_argument("--dssat-root", default="C:/DSSAT48")
    parser.add_argument("--exe", default=None)
    parser.add_argument("--omit-model", action="store_true")
    parser.add_argument("--template", default="templates/maize_template.MZX")
    parser.add_argument("--weather-dir", default="weather")
    parser.add_argument("--output-dir", default="output/multiyear")
    parser.add_argument("--schedule", default="150:50,170:100")
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--min-doy", type=int, default=134)
    parser.add_argument("--max-doy", type=int, default=227)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--F", type=float, default=0.5)
    parser.add_argument("--CR", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--timeout", type=float, default=600, help="seconds per complete DSSAT batch"
    )
    parser.add_argument("--daily-outputs", action="store_true")
    parser.add_argument(
        "--no-plots", action="store_true", help="skip automatic PNG/PDF figures"
    )
    return parser


def save_pareto_plot(run_dir, plt):
    """Read saved candidates and archive to plot the observed frontier."""
    run_dir = Path(run_dir)
    with (run_dir / "candidate_results.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        candidates = [
            r
            for r in csv.DictReader(handle)
            if r["verification_rerun"].lower() != "true"
        ]
    with (run_dir / "pareto_archive.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        frontier = list(csv.DictReader(handle))
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.scatter(
        [float(r["total_n"]) for r in candidates],
        [float(r["mean_yield"]) for r in candidates],
        s=16,
        alpha=0.2,
        label="Evaluated schedules",
    )
    frontier.sort(
        key=lambda r: (float(r["total_n_kg_ha"]), float(r["mean_yield_kg_ha"]))
    )
    ax.plot(
        [float(r["total_n_kg_ha"]) for r in frontier],
        [float(r["mean_yield_kg_ha"]) for r in frontier],
        "o-",
        color="#b74034",
        markersize=5,
        label="Observed Pareto archive",
    )
    ax.set(
        xlabel="Planned nitrogen (kg N/ha)",
        ylabel="Mean yield across weather years (kg/ha)",
        title="Yield–fertilizer trade-offs found by Pareto search",
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    folder = run_dir / "plots"
    folder.mkdir(exist_ok=True)
    try:
        fig.savefig(folder / "pareto_front.png", dpi=220)
    finally:
        plt.close(fig)
    return folder


def run_single(
    args, simulation_cache=None, warm_start_schedules=(), weather_context=None
):
    plt = plotting_backend() if args.mode != "prepare" and not args.no_plots else None
    started = time.perf_counter()
    simulator = MultiYearMaizeSimulator(
        args, simulation_cache=simulation_cache, weather_context=weather_context
    )
    if args.start_from_experiment:
        if args.mode != "optimize" or warm_start_schedules:
            raise ValueError(
                "--start-from-experiment applies to a single optimize run."
            )
        reference = json.loads(
            (Path(args.start_from_experiment) / "yield_reference.json").read_text(
                encoding="utf-8"
            )
        )
        if (
            list(map(int, reference["weather_years"])) != list(simulator.years)
            or reference["nitrogen_cap_kg_ha"] != args.budget
            or reference["min_doy"] != args.min_doy
            or reference["max_doy"] != args.max_doy
            or reference["inputs"]["template_sha256"]
            != simulator.run_metadata["template_sha256"]
            or reference["inputs"]["weather_sha256"]
            != simulator.run_metadata["weather_sha256"]
        ):
            raise ValueError(
                "Stage A warm start uses different years, fertilizer settings, template, or weather."
            )
        warm_start_schedules = [reference["reference_schedule_doy"]]
    print(
        f"Years: {list(simulator.years)}\nResults: {simulator.output_dir}", flush=True
    )
    if args.mode == "prepare":
        simulator.write_experiments(parse_schedule(args.schedule))
        print(
            f"Prepared {len(simulator.years)} experiments; no DSSAT simulations run.\nBatch: {simulator.batch_path}"
        )
        return simulator, None
    print(f"Objective: {args.objective}", flush=True)
    if args.objective == "threshold":
        print(
            f"Shared yield reference: {args.yield_reference:.3f} kg/ha | "
            f"Allowed mean-yield loss: {args.yield_loss_pct:g}% | "
            f"Required mean yield: {(1 - args.yield_loss_pct / 100) * args.yield_reference:.3f} kg/ha",
            flush=True,
        )
    if args.mode == "test":
        result = simulator.evaluate_candidate(parse_schedule(args.schedule))
        simulator.archive_current_outputs()
    else:
        maximum_batches = args.population * (args.generations + 1) + 1
        print(
            f"At most {maximum_batches} batches / {maximum_batches * len(simulator.years)} "
            "yearly simulations, including the final verification rerun; caching can reduce this.",
            flush=True,
        )
        result = simulator.evolutionary_search(
            warm_start_schedules=warm_start_schedules
        )
    description = (
        "Highest-yield Pareto archive representative"
        if args.objective == "pareto"
        else "Selected schedule"
    )
    print(f"\n{description} (DOY, kg N/ha):", result["schedule_doy"])
    for row in result["per_year"]:
        print(f"  {row['weather_year']}: yield {row['HARWT']:.1f}")
    print(
        f"Mean yield: {result['mean_yield']:.1f} kg/ha | N: {result['total_n']} kg/ha"
    )
    if args.objective != "pareto":
        print(f"Aggregate objective: {result['score']:.6f}")
    if args.objective == "threshold":
        print(f"Meets mean-yield threshold: {result['meets_yield_threshold']}")
    print(
        f"Elapsed: {time.perf_counter() - started:.1f}s; DSSAT batches: {simulator.batch_calls}; "
        f"cache hits: {simulator.cache_hits}"
    )
    if args.mode == "test":
        mean_batch = simulator.batch_seconds / simulator.batch_calls
        pilot_batches = args.population * (args.generations + 1) + 1
        print(
            f"This {len(simulator.years)}-year batch took {mean_batch:.2f}s. Rough "
            f"DSSAT-only estimate for population {args.population}, generations {args.generations}: "
            f"{mean_batch * pilot_batches / 60:.1f} min before cache savings. Actual runtime varies."
        )
    print(f"Saved: {simulator.output_dir}")
    if plt is not None:
        print("Saving plots and summary table...", flush=True)
        try:
            folder = (
                save_pareto_plot(simulator.output_dir, plt)
                if args.objective == "pareto" and args.mode == "optimize"
                else save_visualizations(simulator, result, plt)
            )
            if args.mode == "optimize":
                if args.objective != "pareto":
                    save_search_progress(
                        simulator.output_dir / "candidate_results.csv",
                        simulator.output_dir / "search_plots",
                        "search",
                        plt,
                    )
        except Exception:
            print(
                f"Plot generation failed; completed simulation results remain in {simulator.output_dir}",
                flush=True,
            )
            raise
        print(f"Plots and table saved: {folder}", flush=True)
    return simulator, result


def run_threshold_experiment(args):
    """Serial Stage A across seeds, then Stage B across tolerances and seeds."""
    seeds = list(args.seeds) if args.seeds is not None else [args.seed]
    reference_seeds = (
        list(args.reference_seeds) if args.reference_seeds is not None else list(seeds)
    )
    reference_population = (
        args.reference_population
        if args.reference_population is not None
        else args.population
    )
    reference_generations = (
        args.reference_generations
        if args.reference_generations is not None
        else args.generations
    )
    pcts = sorted(args.yield_loss_pcts)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct optimizer seeds.")
    if not reference_seeds or len(set(reference_seeds)) != len(reference_seeds):
        raise ValueError("Provide distinct reference optimizer seeds.")
    if reference_population < 4 or reference_generations < 1:
        raise ValueError(
            "Stage A requires reference population >=4 and reference generations >=1."
        )
    if (
        not pcts
        or len(set(pcts)) != len(pcts)
        or any(not math.isfinite(pct) or not 0 <= pct < 100 for pct in pcts)
    ):
        raise ValueError("Provide distinct, finite yield-loss percentages in [0,100).")
    if (
        args.population < 4
        or args.generations < 1
        or not 0 <= args.CR <= 1
        or not 0 < args.F <= 2
    ):
        raise ValueError(
            "Use population >=4, generations >=1, CR in [0,1], F in (0,2]."
        )
    years = resolve_years(
        args.years, args.weather_dir, getattr(args, "exclude_years", None)
    )
    weather_context = build_weather_context(args, years)
    if not args.no_plots:
        plotting_backend()
    label = (
        str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}_{len(years)}yrs"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    experiment_dir = Path(args.output_dir).resolve() / (
        f"threshold_{label}_pop{args.population}_gen{args.generations}"
        f"_refpop{reference_population}_refgen{reference_generations}"
        f"_budget{args.budget}_seeds{'-'.join(map(str, seeds))}_{timestamp}"
    )
    # Child simulators create their own run directories beneath this experiment.
    # All children use identical years, template, runtime, and weather inputs.
    shared_cache = {}
    reference_runs = []
    maximum_batches = len(reference_seeds) * (
        reference_population * (reference_generations + 1) + 1
    ) + len(seeds) * len(pcts) * (args.population * (args.generations + 1) + 1)
    print(
        f"Threshold experiment: {experiment_dir}\n"
        f"Years ({len(years)}): {list(years)}\n"
        f"Stage A: {len(reference_seeds)} yield searches, population {reference_population}, generations {reference_generations}.\n"
        f"Stage B: {len(seeds) * len(pcts)} nitrogen searches, population {args.population}, generations {args.generations}.\n"
        f"At most {maximum_batches} DSSAT batches / {maximum_batches * len(years)} yearly simulations before cache savings.\n"
        "All runs execute serially in one DSSAT runtime; cached simulation outputs are rescored for each objective.",
        flush=True,
    )
    save_weather_inventory(
        experiment_dir / "weather",
        weather_context,
        None if args.no_plots else plotting_backend(),
    )
    for seed in reference_seeds:
        stage_args = copy.deepcopy(args)
        stage_args.mode = "optimize"
        stage_args.objective = "yield"
        stage_args.seed = seed
        stage_args.population = reference_population
        stage_args.generations = reference_generations
        stage_args.output_dir = str(experiment_dir / "reference_runs")
        simulator, result = run_single(
            stage_args, simulation_cache=shared_cache, weather_context=weather_context
        )
        reference_runs.append((simulator, result))
    reference_simulator, reference_result = max(
        reference_runs, key=lambda pair: pair[1]["mean_yield"]
    )
    yield_reference = reference_result["mean_yield"]
    if yield_reference <= 0:
        raise RuntimeError(
            "Stage A found no positive mean yield; no percentage threshold can be defined."
        )
    reference_document = {
        "yield_reference": yield_reference,
        "definition": "Highest mean HARWT found in Stage A across all reference seeds; fixed for every Stage B run.",
        "weather_years": years,
        "nitrogen_cap_kg_ha": args.budget,
        "min_doy": args.min_doy,
        "max_doy": args.max_doy,
        "seeds": reference_seeds,
        "threshold_seeds": seeds,
        "reference_population": reference_population,
        "reference_generations": reference_generations,
        "reference_seed": reference_simulator.args.seed,
        "reference_schedule_doy": reference_result["schedule_doy"],
        "reference_run": str(reference_simulator.output_dir),
        "thresholds": [
            {
                "yield_loss_pct": pct,
                "required_mean_yield": (1 - pct / 100) * yield_reference,
            }
            for pct in pcts
        ],
        "inputs": {
            key: reference_simulator.run_metadata[key]
            for key in (
                "template_sha256",
                "weather_sha256",
                "executable_sha256",
                "script_sha256",
            )
        },
        "reference_runs": [
            {
                "seed": sim.args.seed,
                "mean_yield": res["mean_yield"],
                "total_n": res["total_n"],
                "run_directory": str(sim.output_dir),
            }
            for sim, res in reference_runs
        ],
    }
    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "yield_reference.json").write_text(
        json.dumps(reference_document, indent=2, allow_nan=False), encoding="utf-8"
    )
    # Freeze the initialization pool before Stage B. Every tolerance receives the
    # same Stage A data; later tolerance searches do not change this pool or reference.
    initialization_pool = copy.deepcopy(shared_cache)
    summaries = []
    selected_runs = []
    all_runs = [sim for sim, result in reference_runs]
    for pct in pcts:
        required_yield = (1 - pct / 100) * yield_reference
        feasible_schedules = [
            schedule
            for schedule, yearly in initialization_pool.items()
            if float(np.mean([row["HARWT"] for row in yearly])) >= required_yield - 1e-9
        ]
        feasible_schedules.sort(
            key=lambda schedule: (
                sum(n for day, n in schedule),
                -float(
                    np.mean([row["HARWT"] for row in initialization_pool[schedule]])
                ),
                schedule,
            )
        )
        # Keep a guaranteed feasible reference and some low-N feasible schedules;
        # leave most of the initial population random to retain search diversity.
        starts = [reference_result["schedule_doy"]]
        for schedule in feasible_schedules:
            if len(starts) >= max(1, args.population // 4):
                break
            if tuple(schedule) != tuple(reference_result["schedule_doy"]):
                starts.append(list(schedule))
        for seed in seeds:
            stage_args = copy.deepcopy(args)
            stage_args.mode = "optimize"
            stage_args.objective = "threshold"
            stage_args.seed = seed
            stage_args.yield_reference = yield_reference
            stage_args.yield_loss_pct = pct
            stage_args.output_dir = str(experiment_dir / f"loss_{pct:g}pct")
            simulator, result = run_single(
                stage_args,
                simulation_cache=shared_cache,
                warm_start_schedules=starts,
                weather_context=weather_context,
            )
            all_runs.append(simulator)
            summary = {
                "yield_loss_pct": pct,
                "seed": seed,
                "weather_years": ",".join(map(str, years)),
                "yield_reference_kg_ha": yield_reference,
                "required_mean_yield_kg_ha": required_yield,
                "meets_yield_threshold": result["meets_yield_threshold"],
                "mean_yield_kg_ha": result["mean_yield"],
                "retained_mean_yield_pct": 100 * result["mean_yield"] / yield_reference,
                "observed_mean_yield_loss_pct": 100
                * (1 - result["mean_yield"] / yield_reference),
                "total_n_kg_ha": result["total_n"],
                "applications": result["num_applications"],
                "yield_sd_across_weather_years_kg_ha": result[
                    "std_yield_across_weather_years"
                ],
                "minimum_year_yield_kg_ha": result["min_yield"],
                "score": result["score"],
                "dssat_batches": simulator.batch_calls,
                "cache_hits": simulator.cache_hits,
                "schedule_doy": json.dumps(result["schedule_doy"]),
                "run_directory": str(simulator.output_dir),
            }
            summaries.append(summary)
            selected_runs.append(
                {
                    "yield_loss_pct": pct,
                    "seed": seed,
                    "result": result,
                    "run_directory": str(simulator.output_dir),
                }
            )
            write_csv(experiment_dir / "threshold_summary.csv", summaries)
    highest_observed_yield = max(
        float(np.mean([row["HARWT"] for row in yearly]))
        for yearly in shared_cache.values()
    )
    experiment_report = {
        "arguments": vars(args),
        "weather_years": years,
        "seeds": seeds,
        "reference_seeds": reference_seeds,
        "reference_population": reference_population,
        "reference_generations": reference_generations,
        "yield_loss_pcts": pcts,
        "yield_reference": yield_reference,
        "highest_mean_yield_observed": highest_observed_yield,
        "higher_yield_found_during_stage_b": highest_observed_yield
        > yield_reference + 1e-6,
        "reference_policy": "Frozen before Stage B; it does not move during or between tolerance searches.",
        "unique_schedules_simulated": len(shared_cache),
        "total_dssat_batches_including_verification": sum(
            sim.batch_calls for sim in all_runs
        ),
        "total_single_year_simulations_including_verification": sum(
            sim.batch_calls for sim in all_runs
        )
        * len(years),
        "total_dssat_seconds": sum(sim.batch_seconds for sim in all_runs),
    }
    (experiment_dir / "experiment_report.json").write_text(
        json.dumps(experiment_report, indent=2, allow_nan=False), encoding="utf-8"
    )
    if experiment_report["higher_yield_found_during_stage_b"]:
        print(
            f"Stage B encountered a higher mean yield ({highest_observed_yield:.1f}) than the fixed "
            f"Stage A reference ({yield_reference:.1f}). The reference was kept fixed for this comparison. "
            "For a stronger reference, increase the Stage A search effort and rerun the full experiment.",
            flush=True,
        )
    if not args.no_plots:
        save_threshold_comparison(experiment_dir, summaries, plotting_backend())
    seed_folder = save_seed_comparison(
        experiment_dir, summaries, None if args.no_plots else plotting_backend()
    )
    print(f"Saved seed comparison: {seed_folder}", flush=True)
    save_weather_evaluation(
        experiment_dir / "weather_report",
        selected_runs,
        reference_result,
        weather_context,
        None if args.no_plots else plotting_backend(),
    )
    print(
        "\nThreshold comparison (all results must meet the shared mean-yield threshold):"
    )
    for row in summaries:
        print(
            f"  loss {row['yield_loss_pct']:g}% | seed {row['seed']} | "
            f"mean yield {row['mean_yield_kg_ha']:.1f} | N {row['total_n_kg_ha']} | "
            f"retained yield {row['retained_mean_yield_pct']:.2f}%"
        )
    print(f"Saved experiment: {experiment_dir}", flush=True)
    return experiment_dir, summaries


def save_threshold_comparison(folder, summaries, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for seed in sorted({row["seed"] for row in summaries}):
        values = sorted(
            (row for row in summaries if row["seed"] == seed),
            key=lambda row: row["yield_loss_pct"],
        )
        x = [row["yield_loss_pct"] for row in values]
        axes[0].plot(
            x,
            [row["total_n_kg_ha"] for row in values],
            marker="o",
            label=f"Seed {seed}",
        )
        axes[1].plot(
            x,
            [row["retained_mean_yield_pct"] for row in values],
            marker="o",
            label=f"Seed {seed}",
        )
    pcts = sorted({row["yield_loss_pct"] for row in summaries})
    axes[1].plot(
        pcts,
        [100 - pct for pct in pcts],
        color="black",
        linestyle="--",
        label="Required minimum",
    )
    axes[0].set(
        xlabel="Allowed mean-yield loss (%)",
        ylabel="Total nitrogen applied (kg N/ha)",
        title="Nitrogen selected at each tolerance",
        xticks=pcts,
    )
    axes[1].set(
        xlabel="Allowed mean-yield loss (%)",
        ylabel="Mean yield retained (% of reference)",
        title="Yield relative to the shared reference",
        xticks=pcts,
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    try:
        for extension in ("png",):
            fig.savefig(
                folder / f"threshold_comparison.{extension}",
                dpi=300,
                bbox_inches="tight",
            )
    finally:
        plt.close(fig)


def save_seed_comparison(experiment_dir, summaries, plt=None):
    """Analyze completed threshold results without launching DSSAT.

    Accept both in-memory numeric rows and csv.DictReader string rows.
    --no-plots still writes statistics and notes. Existing figures in this
    experiment's seed_comparison directory are replaced when regenerated.
    """
    rows = []
    seen = set()
    for source in summaries:
        row = dict(source)
        for key in ("yield_loss_pct", "total_n_kg_ha", "mean_yield_kg_ha"):
            row[key] = float(row[key])
            if not math.isfinite(row[key]):
                raise ValueError(f"Nonfinite seed-comparison value: {key}")
        for key in ("seed", "applications"):
            row[key] = int(row[key])
        pair = row["yield_loss_pct"], row["seed"]
        if pair in seen:
            raise ValueError(f"Duplicate threshold/seed in summary: {pair}")
        seen.add(pair)
        if str(row["meets_yield_threshold"]).lower() != "true":
            raise ValueError(f"Infeasible schedule in seed comparison: {pair}")
        schedule = row["schedule_doy"]
        row["schedule"] = (
            json.loads(schedule) if isinstance(schedule, str) else schedule
        )
        if len(row["schedule"]) != row["applications"] or not math.isclose(
            sum(n for _, n in row["schedule"]), row["total_n_kg_ha"], abs_tol=1e-8
        ):
            raise ValueError(f"Schedule and summary disagree: {pair}")
        rows.append(row)
    if not rows:
        raise ValueError("No completed schedules available for seed comparison.")
    folder = Path(experiment_dir) / "seed_comparison"
    folder.mkdir(parents=True, exist_ok=True)
    pcts = sorted({r["yield_loss_pct"] for r in rows})
    groups = [
        sorted((r for r in rows if r["yield_loss_pct"] == pct), key=lambda r: r["seed"])
        for pct in pcts
    ]
    statistics = []
    for pct, group in zip(pcts, groups):
        record = {
            "yield_loss_pct": pct,
            "seed_count": len(group),
            "seeds": ",".join(str(r["seed"]) for r in group),
        }
        for field, label in (
            ("applications", "applications"),
            ("total_n_kg_ha", "total_n_kg_ha"),
            ("mean_yield_kg_ha", "mean_yield_kg_ha"),
        ):
            values = [r[field] for r in group]
            record[label + "_mean"] = float(np.mean(values))
            record[label + "_sd_across_seeds"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else None
            )
        statistics.append(record)
    write_csv(folder / "seed_summary.csv", statistics)
    (folder / "README.txt").write_text(
        "Source: completed rows in this experiment's threshold_summary.csv.\n"
        "Error bars: sample standard deviation (ddof=1) across seeds at each threshold.\n"
        "One seed: SD is unavailable, saved as a blank, and no error bar is drawn.\n"
        "Yield SD here summarizes variation in mean yield across seeds, not across weather years.\n"
        "Colored points are individual seeds. Black diamonds show means.\n"
        "Schedule marker areas and numeric labels represent kg N/ha per application.\n"
        "Nitrogen amounts are planned totals. Thresholds constrain mean yield across years.\n"
        "Stage B seeds share Stage A starting schedules; similarity is conditional on this initialization.\n"
        "These are best-found schedules, not proven global optima or held-out validation.\n"
        "Figures are PNG. Regeneration replaces same-named files in this folder.\n",
        encoding="utf-8",
    )
    if plt is None:
        return folder
    seed_ids = sorted({r["seed"] for r in rows})
    palette = plt.get_cmap("tab10")
    colors = {seed: palette(i % 10) for i, seed in enumerate(seed_ids)}
    for field, title, ylabel, name in (
        (
            "applications",
            "Number of nitrogen applications",
            "Number of applications",
            "application_count",
        ),
        (
            "total_n_kg_ha",
            "Total nitrogen applied",
            "Planned nitrogen (kg N/ha)",
            "total_nitrogen",
        ),
    ):
        fig, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
        means = [r[field + "_mean"] for r in statistics]
        sds = [r[field + "_sd_across_seeds"] for r in statistics]
        for x, group in enumerate(groups):
            offsets = np.linspace(-0.10, 0.10, len(group)) if len(group) > 1 else [0]
            for offset, row in zip(offsets, group):
                ax.scatter(
                    x + offset, row[field], color=colors[row["seed"]], s=48, zorder=3
                )
            ax.plot(x, means[x], marker="D", color="#172E3D", markersize=6, zorder=4)
            if sds[x] is not None:
                ax.errorbar(
                    x,
                    means[x],
                    yerr=sds[x],
                    fmt="none",
                    color="#172E3D",
                    capsize=6,
                    zorder=4,
                )
            label = (
                f"{means[x]:.2f} ± {sds[x]:.2f}"
                if sds[x] is not None
                else f"{means[x]:.2f}; SD unavailable"
            )
            ax.annotate(
                label,
                (x, means[x] + (sds[x] or 0)),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=11,
            )
        for seed in seed_ids:
            ax.scatter([], [], color=colors[seed], s=48, label=f"Seed {seed}")
        ax.plot(
            [],
            [],
            marker="D",
            color="#172E3D",
            linestyle="none",
            label="Mean (bars: sample SD)",
        )
        ax.set_xticks(range(len(pcts)), [f"{p:g}%" for p in pcts])
        ax.set(
            xlabel="Allowed mean-yield loss (%)",
            ylabel=ylabel,
            title=title + "\nVariation across optimizer seeds",
            xlim=(-0.5, len(pcts) - 0.5),
        )
        upper = max(
            max(r[field] for r in rows), max(m + (s or 0) for m, s in zip(means, sds))
        )
        ax.set_ylim(0, max(1, upper * 1.22))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=min(4, len(seed_ids) + 1),
            fontsize=9,
        )
        save_report_figure(fig, folder, name, plt)
    fig, axes = plt.subplots(
        len(pcts),
        1,
        figsize=(10, 1.7 + sum(max(2.1, 0.7 * len(g)) for g in groups)),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(
        "Application timing and amounts across seeds\nMarker area and labels: kg N/ha per application",
        fontsize=14,
    )
    all_days = []
    for ax, pct, group in zip(axes[:, 0], pcts, groups):
        for i, row in enumerate(group):
            dates, amounts = zip(*row["schedule"])
            all_days.extend(dates)
            ax.scatter(
                dates,
                [i] * len(dates),
                s=np.asarray(amounts) * 3,
                color=colors[row["seed"]],
                edgecolor="white",
                zorder=3,
            )
            for day, amount in row["schedule"]:
                ax.annotate(
                    f"{amount:g}",
                    (day, i),
                    xytext=(0, 16),
                    textcoords="offset points",
                    ha="center",
                    fontsize=10,
                )
        ax.set_yticks(range(len(group)), [f"Seed {r['seed']}" for r in group])
        ax.set_ylim(len(group) - 0.5, -0.85)
        ax.set_title(f"{pct:g}% allowed mean-yield loss", loc="left", fontsize=12)
        ax.grid(axis="x", alpha=0.2)
    axes[-1, 0].set_xlabel("Application day of year (DOY)")
    axes[-1, 0].set_xlim(min(all_days) - 8, max(all_days) + 8)
    save_report_figure(fig, folder, "schedule_comparison", plt)
    return folder


def save_search_progress(candidate_path, folder, prefix, plt):
    """Plot logged candidates and objective-ranked incumbents; never run DSSAT."""
    with Path(candidate_path).open(newline="", encoding="utf-8-sig") as handle:
        raw = list(csv.DictReader(handle))
    rows = []
    for source in raw:
        if str(source.get("verification_rerun", "False")).lower() == "true":
            continue
        row = dict(source)
        row["evaluation_id"] = int(row["evaluation_id"])
        row["num_applications"] = int(row["num_applications"])
        for key in ("total_n", "mean_yield", "score"):
            row[key] = float(row[key])
            if not math.isfinite(row[key]):
                raise ValueError(f"Invalid {key} in {candidate_path}")
        rows.append(row)
    rows.sort(key=lambda r: r["evaluation_id"])
    if not rows or len({r["evaluation_id"] for r in rows}) != len(rows):
        raise ValueError(
            f"Missing candidates or duplicate evaluation IDs in {candidate_path}"
        )
    has_generations = all(str(r.get("generation", "")).strip() for r in rows)
    color_values = [
        int(r["generation"]) if has_generations else r["evaluation_id"] for r in rows
    ]
    color_label = (
        "Generation (0 = initial population)"
        if has_generations
        else "Evaluation order (exact generations were not logged)"
    )
    incumbents, history = [], []
    best, best_key = None, None
    for row in rows:
        key = (
            (row["score"], row["mean_yield"])
            if row["objective_mode"] == "threshold"
            else (row["score"],)
        )
        if best_key is None or key > best_key:
            best, best_key = row, key
        incumbents.append(best)
        history.append(
            {
                "evaluation_id": row["evaluation_id"],
                "generation": row.get("generation", ""),
                "candidate_applications": row["num_applications"],
                "candidate_total_n": row["total_n"],
                "candidate_mean_yield": row["mean_yield"],
                "best_evaluation_id": best["evaluation_id"],
                "best_applications": best["num_applications"],
                "best_total_n": best["total_n"],
                "best_mean_yield": best["mean_yield"],
            }
        )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / f"{prefix}_history.csv", history)
    xs = [r["evaluation_id"] for r in rows]
    # Local plotting RNG does not affect optimizer randomness.
    jitter = np.random.default_rng(0).uniform(-0.09, 0.09, len(rows))
    for field, title, ylabel, suffix in (
        (
            "num_applications",
            "Application counts during the search",
            "Number of applications",
            "apps",
        ),
        (
            "total_n",
            "Nitrogen amounts during the search",
            "Planned nitrogen (kg N/ha)",
            "nitrogen",
        ),
    ):
        fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
        actual = np.array([r[field] for r in rows], dtype=float)
        shown = actual + jitter if field == "num_applications" else actual
        points = ax.scatter(
            xs,
            shown,
            c=color_values,
            cmap="viridis",
            s=23,
            alpha=0.7,
            linewidths=0,
            label="Evaluated candidate",
            zorder=2,
        )
        ax.step(
            xs,
            [r[field] for r in incumbents],
            where="post",
            color="#17232B",
            linewidth=2.4,
            label="Best-so-far schedule by optimization objective",
            zorder=4,
        )
        ax.scatter(
            xs[-1],
            incumbents[-1][field],
            marker="*",
            s=160,
            color="#17232B",
            edgecolors="white",
            zorder=5,
        )
        label = prefix.replace("_", " · ")
        ax.set_title(
            f"{title}\n{label} | {len(rows)} logged candidates",
            loc="left",
            fontsize=14,
            pad=12,
        )
        ax.set_xlabel("Candidate evaluation order (includes reused simulations)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(xs[0] - 5, xs[-1] + 10)
        if field == "num_applications":
            ax.set_yticks(range(int(actual.min()), int(actual.max()) + 1))
            ax.set_ylim(actual.min() - 0.45, actual.max() + 0.65)
            note = "Dot heights are offset slightly to reveal overlap; application counts are integers."
        else:
            ax.set_ylim(0, max(actual.max(), 1) * 1.1)
            note = "Line follows the objective-ranked schedule, not a fitted trend or the lowest-N candidate."
        ax.text(0, -0.17, note, transform=ax.transAxes, fontsize=9, color="#4A5B67")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0, -0.24),
            ncol=2,
            fontsize=9,
            frameon=False,
        )
        colorbar = fig.colorbar(points, ax=ax, pad=0.025)
        colorbar.set_label(color_label, fontsize=10)
        output_name = f"{prefix}_{suffix}"
        try:
            fig.savefig(folder / f"{output_name}.png", dpi=250, bbox_inches="tight")
        finally:
            plt.close(fig)
        # Clean up the PDF made by earlier versions of this search report.
        (folder / f"{output_name}.pdf").unlink(missing_ok=True)
    (folder / f"{prefix}_notes.txt").write_text(
        f"Source: {candidate_path}\nCandidates plotted: {len(rows)}\nColors: {color_label}\n"
        "Final verification reruns are excluded. Shared-cache evaluations are included.\n"
        "Repeated local-cache hits absent from the input file cannot be restored.\n"
        "Black line: best-so-far schedule using the original objective ranking.\n"
        "Threshold ranking minimizes N among feasible schedules; exact N ties prefer higher mean yield.\n"
        "Application count itself is not the optimization objective.\n"
        "Shared Stage A starting schedules may provide good solutions immediately.\n"
        "Nitrogen varies in these runs; these are not fixed-N comparisons.\n"
        "Generation is used only when recorded for every candidate, never inferred from population size.\n",
        encoding="utf-8",
    )
    save_application_outcomes(rows, folder, prefix, plt)
    return history


def save_application_outcomes(rows, folder, prefix, plt):
    """Plot evaluated schedules using mean yield and yield / planned fertilizer N."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(r["total_n"] <= 0 for r in rows):
        raise ValueError(
            "Yield per planned N requires positive total_n for every candidate."
        )
    has_generations = all(str(r.get("generation", "")).strip() for r in rows)
    colors = [
        int(r["generation"]) if has_generations else r["evaluation_id"] for r in rows
    ]
    color_label = (
        "Generation (0 = initial population)"
        if has_generations
        else "Evaluation order (generations not logged)"
    )
    counts = np.array([r["num_applications"] for r in rows])
    xs = counts + np.random.default_rng(0).uniform(-0.12, 0.12, len(rows))
    records = [
        {
            "evaluation_id": r["evaluation_id"],
            "generation": r.get("generation", ""),
            "applications": r["num_applications"],
            "planned_n_kg_ha": r["total_n"],
            "mean_yield_kg_ha": r["mean_yield"],
            "yield_per_planned_n": r["mean_yield"] / r["total_n"],
        }
        for r in rows
    ]
    write_csv(folder / f"{prefix}_outcomes.csv", records)
    for field, suffix, title, ylabel in (
        (
            "yield_per_planned_n",
            "nue",
            "Yield per unit of fertilizer N",
            "Mean grain yield / planned N (kg grain/kg N)",
        ),
        (
            "mean_yield_kg_ha",
            "yield",
            "Yield versus application count",
            "Mean grain yield across weather years (kg/ha)",
        ),
    ):
        fig, ax = plt.subplots(figsize=(11, 7))
        fig.subplots_adjust(left=0.11, right=0.88, bottom=0.23, top=0.86)
        points = ax.scatter(
            xs,
            [r[field] for r in records],
            c=colors,
            cmap="viridis",
            s=24,
            alpha=0.65,
            linewidths=0,
        )
        ax.set_title(
            f"{title}\n{prefix.replace('_', ' · ')} | {len(rows)} evaluated schedules",
            loc="left",
        )
        ax.set_xlabel("Number of fertilizer applications")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(int(counts.min()), int(counts.max()) + 1))
        ax.set_xlim(counts.min() - 0.5, counts.max() + 0.5)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.colorbar(points, ax=ax, pad=0.025).set_label(color_label)
        fig.text(
            0.11,
            0.065,
            "Each dot is one schedule; small horizontal offsets reveal overlap. Includes schedules below the yield threshold.\n"
            "Total N varies across schedules. Efficiency = mean yield / planned N, not fertilizer-N recovery.",
            fontsize=9,
            color="#4A5B67",
            va="bottom",
            linespacing=1.6,
        )
        try:
            fig.savefig(
                folder / f"{prefix}_apps_{suffix}.png", dpi=220, bbox_inches="tight"
            )
        finally:
            plt.close(fig)


def save_combined_search_progress(grouped, folder, plt):
    """One applications PNG per threshold, with all seeds and candidate dots."""
    import matplotlib.patheffects as pe

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for pct, seeds in sorted(grouped.items()):
        fig, ax = plt.subplots(figsize=(11, 7))
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.29, top=0.91)
        palette = plt.get_cmap("tab10")
        ordered = sorted(seeds)
        colors = {seed: palette(i % 10) for i, seed in enumerate(ordered)}
        for i, seed in enumerate(ordered):
            history = seeds[seed]
            xs = np.array([r["evaluation_id"] for r in history])
            counts = np.array([r["candidate_applications"] for r in history])
            offset = (i - (len(ordered) - 1) / 2) * 0.18
            jitter = np.random.default_rng(seed).uniform(-0.045, 0.045, len(history))
            ax.scatter(
                xs,
                counts + offset + jitter,
                s=13,
                alpha=0.35,
                color=colors[seed],
                edgecolors="none",
                rasterized=True,
                label=f"Seed {seed} candidates",
                zorder=2,
            )
            ax.step(
                xs,
                [r["best_applications"] + offset for r in history],
                where="post",
                linewidth=3.5,
                path_effects=[pe.Stroke(linewidth=6, foreground="white"), pe.Normal()],
                color=colors[seed],
                label=f"Seed {seed} best so far",
                zorder=5,
            )
        ax.set_title(
            f"{pct:g}% allowed yield loss: applications during search", loc="left"
        )
        ax.set_xlabel("Candidate evaluation order (each seed has its own search)")
        ax.set_ylabel("Number of applications")
        all_counts = [r["candidate_applications"] for h in seeds.values() for r in h]
        ax.set_yticks(range(min(all_counts), max(all_counts) + 1))
        ax.set_ylim(min(all_counts) - 0.5, max(all_counts) + 0.6)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.54, 0.18),
            frameon=False,
            fontsize=9,
            columnspacing=2,
            handlelength=2.5,
        )
        fig.text(
            0.09,
            0.035,
            "Dots: evaluated schedules. Lines: best-so-far schedules by the optimization objective.\n"
            "Small vertical offsets separate seeds; application counts are integers.",
            fontsize=9,
            color="#4A5B67",
            va="bottom",
            linespacing=1.6,
        )
        name = f"loss{pct:g}_combined_apps"
        try:
            fig.savefig(folder / f"{name}.png", dpi=250, bbox_inches="tight")
        finally:
            plt.close(fig)
        (folder / f"{name}.pdf").unlink(missing_ok=True)
        print(f"Saved {folder / (name + '.png')}", flush=True)


def save_combined_outcomes(grouped, folder, plt):
    """Combine seeds on one set of axes per threshold and outcome."""
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    markers = ["o", "^", "s", "D", "v", "P", "X"]
    for pct, seeds in sorted(grouped.items()):
        all_rows = [r for history in seeds.values() for r in history]
        has_generations = all(str(r.get("generation", "")).strip() for r in all_rows)
        color_key = "generation" if has_generations else "evaluation_id"
        color_label = (
            "Generation" if has_generations else "Evaluation order within each seed"
        )
        vals = [int(r[color_key]) for r in all_rows]
        norm = Normalize(min(vals), max(max(vals), min(vals) + 1))
        counts = [r["candidate_applications"] for r in all_rows]
        if any(r["candidate_total_n"] <= 0 for r in all_rows):
            raise ValueError("Combined NUE plots require positive planned N.")
        for suffix, ylabel, title in (
            (
                "nue",
                "Partial factor productivity (kg grain/kg N)",
                "Yield per unit of fertilizer N",
            ),
            (
                "yield",
                "Mean grain yield across weather years (kg/ha)",
                "Yield versus application count",
            ),
        ):
            fig, ax = plt.subplots(figsize=(11, 7.5))
            fig.subplots_adjust(left=0.11, right=0.88, bottom=0.28, top=0.87)
            handles = []
            for i, (seed, history) in enumerate(sorted(seeds.items())):
                offset = (i - (len(seeds) - 1) / 2) * min(0.18, 0.6 / len(seeds))
                xs = np.array(
                    [r["candidate_applications"] for r in history], dtype=float
                )
                xs += offset + np.random.default_rng(seed).uniform(
                    -0.045, 0.045, len(history)
                )
                ys = [
                    r["candidate_mean_yield"]
                    / (r["candidate_total_n"] if suffix == "nue" else 1)
                    for r in history
                ]
                marker = markers[i % len(markers)]
                points = ax.scatter(
                    xs,
                    ys,
                    c=[int(r[color_key]) for r in history],
                    cmap="viridis",
                    norm=norm,
                    marker=marker,
                    s=20,
                    alpha=0.55,
                    linewidths=0,
                )
                handles.append(
                    Line2D(
                        [],
                        [],
                        marker=marker,
                        linestyle="none",
                        color="#555555",
                        label=f"Seed {seed}",
                        markersize=7,
                    )
                )
            ax.set_title(
                f"{pct:g}% allowed yield loss | {title}\nAll {len(seeds)} seeds · {len(all_rows)} evaluated schedules",
                loc="left",
            )
            ax.set_xlabel("Number of fertilizer applications")
            ax.set_ylabel(ylabel)
            ax.set_xticks(range(min(counts), max(counts) + 1))
            ax.set_xlim(min(counts) - 0.5, max(counts) + 0.5)
            ax.grid(alpha=0.18)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.colorbar(points, ax=ax, pad=0.025).set_label(color_label)
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.48, 0.18),
                ncol=min(len(seeds), 5),
                frameon=False,
            )
            note = (
                "Color shows generation."
                if has_generations
                else "Color shows evaluation order; exact generations were not logged."
            )
            fig.text(
                0.11,
                0.035,
                "Shapes identify seeds; horizontal offsets reveal overlap. Each dot is one evaluated schedule.\n"
                + note
                + " Includes schedules below the yield threshold.\n"
                + "Total N varies. Efficiency = mean yield / planned N; it is not fertilizer-N recovery.",
                fontsize=9,
                color="#4A5B67",
                linespacing=1.6,
                va="bottom",
            )
            try:
                fig.savefig(
                    folder / f"loss{pct:g}_combined_{suffix}.png",
                    dpi=220,
                    bbox_inches="tight",
                )
            finally:
                plt.close(fig)


def report_search_experiment(args):
    """Read saved summary and candidate CSVs only. No weather or simulator needed."""
    if not args.experiment_dir:
        raise ValueError("--mode search-report requires --experiment-dir.")
    if args.no_plots:
        raise ValueError("Omit --no-plots to generate search figures.")
    root = Path(args.experiment_dir).expanduser().resolve()
    with (root / "threshold_summary.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        summaries = list(csv.DictReader(handle))
    if not summaries:
        raise ValueError("No completed runs in threshold_summary.csv.")
    plt = plotting_backend()
    folder = root / "search_plots"
    seen = set()
    grouped = {}
    for row in summaries:
        pct, seed = float(row["yield_loss_pct"]), int(row["seed"])
        if (pct, seed) in seen:
            raise ValueError("Duplicate threshold and seed in summary.")
        seen.add((pct, seed))
        # Prefer the selected experiment after it has been moved or renamed.
        pattern = f"loss_{pct:g}pct/optimize_threshold_loss{pct:g}pct_seed{seed}_*/candidate_results.csv"
        matches = list(root.glob(pattern))
        if len(matches) > 1:
            raise ValueError(f"Ambiguous saved run: {pattern}")
        candidate = (
            matches[0]
            if matches
            else Path(row["run_directory"]) / "candidate_results.csv"
        )
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Candidate results missing for loss {pct:g}%, seed {seed}: {candidate}"
            )
        history = save_search_progress(
            candidate, folder, f"loss{pct:g}_seed{seed}", plt
        )
        grouped.setdefault(pct, {})[seed] = history
    combined_folder = folder / "combined"
    save_combined_search_progress(grouped, combined_folder, plt)
    save_slide_outcomes(root, combined_folder)
    print(f"Combined figures: {combined_folder}", flush=True)
    print(
        f"Saved search figures: {folder}\nNo DSSAT simulations were rerun.", flush=True
    )
    return folder


def report_objective_comparison(args):
    """Compare saved threshold, weighted, and Pareto outcomes without DSSAT."""
    if not args.experiment_dir or not args.weighted_runs or not args.pareto_runs:
        raise ValueError("Supply --experiment-dir, --weighted-runs, and --pareto-runs.")
    root = Path(args.experiment_dir).expanduser().resolve()
    with (root / "threshold_summary.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        thresholds = list(csv.DictReader(handle))
    reference = json.loads((root / "yield_reference.json").read_text(encoding="utf-8"))
    if not thresholds:
        raise ValueError("No saved threshold schedules.")
    first = thresholds[0]
    pattern = (
        f"loss_{float(first['yield_loss_pct']):g}pct/"
        f"optimize_threshold_loss{float(first['yield_loss_pct']):g}pct_seed{int(first['seed'])}_*/run_config.json"
    )
    stage_configs = list(root.glob(pattern))
    if len(stage_configs) != 1:
        raise ValueError(f"Cannot locate one threshold run configuration: {pattern}")
    stage_args = json.loads(stage_configs[0].read_text(encoding="utf-8"))["arguments"]
    experiments = {"weighted": {}, "pareto": {}}
    for method, paths in (
        ("weighted", args.weighted_runs),
        ("pareto", args.pareto_runs),
    ):
        for supplied in paths:
            path = Path(supplied).expanduser().resolve()
            config = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
            settings = config["arguments"]
            seed = int(settings["seed"])
            if (
                settings["objective"] != method
                or seed in experiments[method]
                or any(
                    float(settings[k]) != float(stage_args[k])
                    for k in ("population", "generations", "F", "CR")
                )
                or list(map(int, config["weather_years"]))
                != list(map(int, reference["weather_years"]))
                or int(settings["budget"]) != int(reference["nitrogen_cap_kg_ha"])
                or int(settings["min_doy"]) != int(reference["min_doy"])
                or int(settings["max_doy"]) != int(reference["max_doy"])
                or config["template_sha256"] != reference["inputs"]["template_sha256"]
                or config["executable_sha256"]
                != reference["inputs"]["executable_sha256"]
                or config["weather_sha256"] != reference["inputs"]["weather_sha256"]
            ):
                raise ValueError(f"Incompatible or duplicate {method} run: {path}")
            if method == "weighted":
                payload = json.loads((path / "best.json").read_text(encoding="utf-8"))
            else:
                with (path / "pareto_archive.csv").open(
                    newline="", encoding="utf-8-sig"
                ) as handle:
                    payload = list(csv.DictReader(handle))
            experiments[method][seed] = payload
    seeds = {int(r["seed"]) for r in thresholds}
    if any(set(runs) != seeds for runs in experiments.values()):
        raise ValueError(
            "Both methods need exactly the same seeds as the threshold experiment."
        )
    rows = []
    for threshold in thresholds:
        seed = int(threshold["seed"])
        pct = float(threshold["yield_loss_pct"])
        required = float(threshold["required_mean_yield_kg_ha"])
        candidates = [
            (
                "threshold",
                float(threshold["mean_yield_kg_ha"]),
                float(threshold["total_n_kg_ha"]),
                int(threshold["applications"]),
                threshold["schedule_doy"],
            ),
        ]
        weighted = experiments["weighted"][seed]
        candidates.append(
            (
                "weighted",
                weighted["mean_yield"],
                weighted["total_n"],
                weighted["num_applications"],
                json.dumps(weighted["schedule_doy"]),
            )
        )
        archive = experiments["pareto"][seed]
        feasible = [
            r for r in archive if float(r["mean_yield_kg_ha"]) >= required - 1e-9
        ]
        chosen = (
            min(
                feasible,
                key=lambda r: (
                    float(r["total_n_kg_ha"]),
                    -float(r["mean_yield_kg_ha"]),
                ),
            )
            if feasible
            else max(archive, key=lambda r: float(r["mean_yield_kg_ha"]))
        )
        candidates.append(
            (
                "pareto",
                float(chosen["mean_yield_kg_ha"]),
                float(chosen["total_n_kg_ha"]),
                int(chosen["applications"]),
                chosen["schedule_doy"],
            )
        )
        for method, y, n, apps, schedule in candidates:
            rows.append(
                {
                    "yield_loss_pct": pct,
                    "seed": seed,
                    "method": method,
                    "mean_yield_kg_ha": y,
                    "total_n_kg_ha": n,
                    "applications": apps,
                    "required_mean_yield_kg_ha": required,
                    "meets_yield_threshold": y >= required - 1e-9,
                    "schedule_doy": schedule,
                }
            )
    folder = root / "objective_comparison"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "objective_comparison.csv", rows)
    if not args.no_plots:
        plt = plotting_backend()
        marks = {"threshold": "o", "weighted": "s", "pareto": "^"}
        for pct in sorted({r["yield_loss_pct"] for r in rows}):
            fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
            group = [r for r in rows if r["yield_loss_pct"] == pct]
            for method, mark in marks.items():
                members = [r for r in group if r["method"] == method]
                ax.scatter(
                    [r["total_n_kg_ha"] for r in members],
                    [r["mean_yield_kg_ha"] for r in members],
                    marker=mark,
                    s=70,
                    label=method.title(),
                )
                for r in members:
                    ax.annotate(
                        f"S{r['seed']}",
                        (r["total_n_kg_ha"], r["mean_yield_kg_ha"]),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=8,
                    )
            ax.axhline(
                group[0]["required_mean_yield_kg_ha"],
                ls="--",
                color="#555555",
                label=f"{pct:g}% required yield",
            )
            ax.set(
                xlabel="Planned fertilizer N (kg/ha)",
                ylabel="Mean yield (kg/ha)",
                title=f"Objective comparison | {pct:g}% allowed yield loss",
            )
            ax.grid(alpha=0.2)
            ax.legend(frameon=False)
            fig.savefig(folder / f"loss{pct:g}_objectives.png", dpi=220)
            plt.close(fig)
    print(f"Saved comparison: {folder}\nNo DSSAT simulations were rerun.", flush=True)
    return folder


def read_slide_experiment(root):
    with (root / "threshold_summary.csv").open(newline="", encoding="utf-8-sig") as f:
        summary = list(csv.DictReader(f))
    if not summary:
        raise ValueError("No rows in threshold_summary.csv")
    groups = {}
    for selected in summary:
        pct, seed = float(selected["yield_loss_pct"]), int(selected["seed"])
        run_glob = (
            f"loss_{pct:g}pct/"
            f"optimize_threshold_loss{pct:g}pct_seed{seed}_*/candidate_results.csv"
        )
        matches = list(root.glob(run_glob))
        if len(matches) != 1:
            # Older experiments can refer to a run elsewhere on disk.
            fallback = Path(selected["run_directory"]) / "candidate_results.csv"
            if len(matches) > 1 or not fallback.is_file():
                raise FileNotFoundError(
                    f"Expected one candidate CSV for {pct:g}%, seed {seed}: {run_glob}"
                )
            source = fallback
        else:
            source = matches[0]
        with source.open(newline="", encoding="utf-8-sig") as f:
            candidates = list(csv.DictReader(f))
        parsed = []
        for row in candidates:
            if row.get("verification_rerun", "").lower() == "true":
                continue
            n = float(row["total_n"])
            y = float(row["mean_yield"])
            apps = int(row["num_applications"])
            if not (n > 0 and math.isfinite(n) and math.isfinite(y) and apps >= 1):
                raise ValueError(f"Invalid candidate in {source}")
            parsed.append((apps, y, y / n))
        if not parsed:
            raise ValueError(f"No candidates in {source}")
        key = (pct, seed)
        if key in groups:
            raise ValueError(f"Duplicate threshold/seed: {key}")
        groups[key] = {"rows": np.asarray(parsed), "selected": selected}
    return groups


def save_slide_outcomes(root, dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    COLORS = ["#087e8b", "#db6a35", "#6256a8", "#a13b67", "#607e32"]
    MARKERS = ["o", "^", "s", "D", "v"]
    groups = read_slide_experiment(root)
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 17,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )
    for pct in sorted({key[0] for key in groups}):
        entries = [
            (seed, groups[(pct, seed)]) for p, seed in sorted(groups) if p == pct
        ]
        limits = [
            float(item["selected"]["required_mean_yield_kg_ha"]) for _, item in entries
        ]
        if max(limits) - min(limits) > 1e-4:
            raise ValueError(f"Seeds at {pct:g}% have different yield requirements")
        counts = np.concatenate([item["rows"][:, 0] for _, item in entries])
        npoints = sum(len(item["rows"]) for _, item in entries)
        for index, name, ylabel in (
            (1, "yield", "Mean grain yield (kg/ha)"),
            (2, "nue", "Partial factor productivity (kg grain/kg N)"),
        ):
            fig, low = plt.subplots(figsize=(13.3, 7.4), facecolor="white")
            fig.subplots_adjust(left=0.095, right=0.975, top=0.84, bottom=0.16)
            axes = [low]
            overview = None
            if name == "nue":
                all_y = np.concatenate([item["rows"][:, index] for _, item in entries])
                split = max(90.0, math.ceil(float(np.percentile(all_y, 99)) / 10) * 10)
                if float(all_y.max()) > split:
                    low.set_ylim(max(0, float(all_y.min()) - 5), split)
                    overview = low.inset_axes([0.68, 0.55, 0.30, 0.40])
                    overview.set_ylim(
                        max(0, float(all_y.min()) - 5), float(all_y.max()) * 1.05
                    )
                    axes.append(overview)
            for j, (seed, item) in enumerate(entries):
                rows = item["rows"]
                offset = (j - (len(entries) - 1) / 2) * min(
                    0.25, 0.85 / max(1, len(entries))
                )
                rng = np.random.default_rng(
                    int(seed) + (1000 if name == "yield" else 2000)
                )
                jitter = rng.uniform(-0.075, 0.075, len(rows))
                x = rows[:, 0] + offset + jitter
                color, marker = COLORS[j % len(COLORS)], MARKERS[j % len(MARKERS)]
                for ax in axes:
                    ax.scatter(
                        x,
                        rows[:, index],
                        s=95,
                        alpha=0.85,
                        color=color,
                        marker=marker,
                        edgecolors="white",
                        linewidths=0.25,
                        rasterized=True,
                    )
                    # The median remains legible when hundreds of candidates overlap.
                    app_values = sorted(set(rows[:, 0].astype(int)))
                    mx = np.asarray(app_values, dtype=float) + offset
                    med = [np.median(rows[rows[:, 0] == a, index]) for a in app_values]
                    ax.scatter(
                        mx, med, s=65, marker="_", linewidths=2.7, color=color, zorder=5
                    )
                selected = item["selected"]
                app = int(selected["applications"])
                y = float(selected["mean_yield_kg_ha"])
                if name == "nue":
                    y /= float(selected["total_n_kg_ha"])
                for ax in axes:
                    ax.scatter(
                        [app + offset],
                        [y],
                        s=350,
                        marker="*",
                        color=color,
                        edgecolors="#18262d",
                        linewidths=0.8,
                        zorder=7,
                    )
            if name == "yield":
                low.axhline(
                    limits[0],
                    color="#18262d",
                    linewidth=1.7,
                    linestyle=(0, (5, 4)),
                    label="Required mean yield",
                )
                all_y = np.concatenate([item["rows"][:, index] for _, item in entries])
                spread = max(1.0, float(all_y.max() - all_y.min()))
                low.set_ylim(
                    max(0, float(all_y.min()) - 0.09 * spread),
                    float(all_y.max()) + 0.09 * spread,
                )
            for ax in axes:
                ax.set_xlim(int(counts.min()) - 0.55, int(counts.max()) + 0.55)
                ax.set_xticks(range(int(counts.min()), int(counts.max()) + 1))
                ax.grid(axis="y", color="#d6dde1", alpha=0.7, linewidth=0.8)
                ax.set_axisbelow(True)
                ax.spines["right"].set_visible(False)
                if ax is low:
                    ax.set_xlabel("Number of fertilizer applications", labelpad=7)
            if overview is not None:
                overview.set_title("Full range: all candidates", fontsize=9)
                overview.tick_params(labelsize=7)
                overview.set_facecolor("#ffffff")
            label = (
                "Partial factor productivity of N"
                if name == "nue"
                else "Mean grain yield"
            )
            fig.suptitle(
                f"{pct:g}% allowed yield loss  |  {label}",
                x=0.095,
                ha="left",
                y=0.965,
                fontsize=19,
            )
            low.set_ylabel(ylabel)
            legends = [
                Line2D(
                    [],
                    [],
                    marker=MARKERS[j % len(MARKERS)],
                    color=COLORS[j % len(COLORS)],
                    linestyle="none",
                    markersize=8,
                    label=f"Seed {seed}",
                )
                for j, (seed, _) in enumerate(entries)
            ]
            legends += [
                Line2D(
                    [],
                    [],
                    marker="_",
                    color="#29333a",
                    linestyle="none",
                    markersize=14,
                    markeredgewidth=3,
                    label="Candidate median",
                ),
                Line2D(
                    [],
                    [],
                    marker="*",
                    markerfacecolor="white",
                    markeredgecolor="#29333a",
                    color="none",
                    linestyle="none",
                    markersize=12,
                    label="Selected schedule",
                ),
            ]
            if name == "yield":
                legends.append(
                    Line2D(
                        [],
                        [],
                        color="#18262d",
                        linestyle="--",
                        label="Yield requirement",
                    )
                )
            fig.legend(
                handles=legends,
                loc="upper right",
                bbox_to_anchor=(0.975, 0.915),
                ncol=len(legends),
                fontsize=10,
                frameon=False,
                columnspacing=1.4,
            )
            if name == "nue":
                note = (
                    "Each dot is an evaluated schedule; bars show medians. Main view zooms in; inset shows the full range. "
                    "Total N differs across candidates. This ratio is not fertilizer-N recovery."
                )
            else:
                note = (
                    "Each dot is an evaluated schedule; bars show medians. "
                    "Dashed line is the shared mean-yield requirement. Total N differs across candidates."
                )
            fig.text(
                0.095,
                0.055,
                f"{len(entries)} seeds · {npoints:,} candidate evaluations. {note}",
                color="#45545c",
                fontsize=10,
                ha="left",
                wrap=True,
            )
            path = dest / f"loss{pct:g}_combined_{name}.png"
            fig.savefig(path, dpi=200, facecolor="white")
            plt.close(fig)
            print(path)


def save_fixed_n_search_history(records, folder, plt):
    """Show logged candidates and best-so-far schedules at each saved generation."""
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import MaxNLocator

    histories = {"all_candidates": [], "best_by_generation": []}
    for selected in records:
        run = Path(selected["run_directory"])
        for source_name, target in (
            ("candidate_results.csv", "all_candidates"),
            ("convergence.csv", "best_by_generation"),
        ):
            source = run / source_name
            if not source.is_file():
                print(f"History unavailable: {source}")
                continue
            with source.open(newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if str(row.get("verification_rerun", "")).lower() == "true":
                        continue
                    gen = str(row.get("generation", "")).strip()
                    if not gen:
                        raise ValueError(
                            f"Generation not recorded in {source}; cannot color by generation."
                        )
                    n = float(
                        row["total_n" if target == "all_candidates" else "best_total_n"]
                    )
                    apps = int(
                        row[
                            (
                                "num_applications"
                                if target == "all_candidates"
                                else "best_num_applications"
                            )
                        ]
                    )
                    y = float(
                        row[
                            (
                                "mean_yield"
                                if target == "all_candidates"
                                else "best_mean_yield"
                            )
                        ]
                    )
                    if (
                        n != selected["total_n_kg_ha"]
                        or apps != selected["applications"]
                    ):
                        raise ValueError(
                            f"History violates fixed N or application count: {source}"
                        )
                    histories[target].append(
                        {
                            "applications": apps,
                            "seed": selected["seed"],
                            "generation": int(gen),
                            "evaluation_id": row.get("evaluation_id", ""),
                            "mean_yield_kg_ha": y,
                            "partial_factor_productivity": y / n,
                        }
                    )
    seeds = sorted({r["seed"] for r in records})
    counts = sorted({r["applications"] for r in records})
    markers = ["o", "^", "s", "D", "v", "P", "X"]
    for kind, rows in histories.items():
        if not rows:
            continue
        write_csv(folder / f"{kind}.csv", rows)
        norm = Normalize(0, max(1, max(r["generation"] for r in rows)))
        title = (
            "All logged candidate schedules"
            if kind == "all_candidates"
            else "Best-so-far schedule at each generation"
        )
        for metric, suffix, ylabel in (
            ("mean_yield_kg_ha", "yield", "Mean grain yield (kg/ha)"),
            (
                "partial_factor_productivity",
                "pfp",
                "Partial factor productivity (kg grain/kg N)",
            ),
        ):
            fig, ax = plt.subplots(figsize=(12, 7))
            fig.subplots_adjust(left=0.12, right=0.86, bottom=0.20, top=0.76)
            fig.suptitle(
                f"{title}\nFixed N: {records[0]['total_n_kg_ha']:g} kg/ha | {records[0]['weather_years']} weather years",
                y=0.98,
                fontsize=15,
            )
            for i, seed in enumerate(seeds):
                members = [r for r in rows if r["seed"] == seed]
                rng = np.random.default_rng(seed + 3000)
                offset = (i - (len(seeds) - 1) / 2) * min(0.12, 0.65 / len(seeds))
                xs = (
                    np.array([r["applications"] for r in members])
                    + offset
                    + rng.uniform(-0.045, 0.045, len(members))
                )
                ax.scatter(
                    xs,
                    [r[metric] for r in members],
                    c=[r["generation"] for r in members],
                    cmap="viridis",
                    norm=norm,
                    marker=markers[i % len(markers)],
                    s=18 if kind == "all_candidates" else 45,
                    alpha=0.38 if kind == "all_candidates" else 0.8,
                    linewidths=0,
                    rasterized=True,
                )
            bar = fig.colorbar(
                ScalarMappable(norm=norm, cmap="viridis"),
                ax=ax,
                pad=0.025,
                fraction=0.045,
            )
            bar.set_label("Generation (0 = initial population)")
            bar.locator = MaxNLocator(integer=True, nbins=6)
            bar.update_ticks()
            handles = [
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker=markers[i % len(markers)],
                    color="#405461",
                    markersize=7,
                    label=f"Seed {seed}",
                )
                for i, seed in enumerate(seeds)
            ]
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.855),
                ncol=min(5, len(seeds)),
                frameon=False,
            )
            ax.set(
                xticks=counts, xlabel="Number of fertilizer applications", ylabel=ylabel
            )
            ax.set_xlim(min(counts) - 0.5, max(counts) + 0.5)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            caption = (
                "Each dot is a logged candidate evaluation; final verification reruns are excluded."
                if kind == "all_candidates"
                else "Each dot is the incumbent at a generation; unchanged incumbents appear in multiple generations."
            )
            fig.text(
                0.12,
                0.05,
                caption
                + "\nShapes identify seeds; colors identify generations. Horizontal offsets reveal overlapping values.",
                fontsize=10,
                color="#45545c",
            )
            fig.savefig(folder / f"{kind}_{suffix}.png", dpi=250, bbox_inches="tight")
            plt.close(fig)


def report_fixed_n(args):
    """Compare completed fixed-N searches from disk; never initialize DSSAT."""
    if not args.experiment_dir:
        raise ValueError("--mode fixed-n-report requires --experiment-dir.")
    root = Path(args.experiment_dir).resolve()
    records, seen, baseline = [], set(), None
    for path in sorted(root.rglob("best.json")):
        config = json.loads(
            (path.parent / "run_config.json").read_text(encoding="utf-8")
        )
        settings = config["arguments"]
        n, k = settings.get("fixed_total_n"), settings.get("fixed_applications")
        if n is None or k is None:
            raise ValueError(f"Not a fixed-N result: {path}")
        key = (int(k), int(settings["seed"]))
        if key in seen:
            raise ValueError(
                f"Multiple completed runs for applications={k}, seed={key[1]}. Move the extra run outside this experiment folder before reporting."
            )
        seen.add(key)
        signature = {
            field: config.get(field)
            for field in (
                "weather_years",
                "template_sha256",
                "weather_sha256",
                "executable_sha256",
            )
        }
        signature["settings"] = {
            field: settings.get(field)
            for field in (
                "fixed_total_n",
                "objective",
                "budget",
                "min_doy",
                "max_doy",
                "population",
                "generations",
                "F",
                "CR",
            )
        }
        if baseline is None:
            baseline = signature
        elif signature != baseline:
            raise ValueError(
                f"Different weather, inputs, constraints or search settings: {path}"
            )
        best = json.loads(path.read_text(encoding="utf-8"))
        schedule = best["schedule_doy"]
        if (
            int(best["num_applications"]) != k
            or len(schedule) != k
            or float(best["total_n"]) != n
            or sum(float(v) for _, v in schedule) != n
        ):
            raise ValueError(f"Selected schedule violates fixed N/count: {path}")
        yearly = best.get("per_year", [])
        if not yearly:
            with (path.parent / "best_by_year.csv").open(
                newline="", encoding="utf-8-sig"
            ) as f:
                yearly = list(csv.DictReader(f))
        if sorted(int(r["weather_year"]) for r in yearly) != sorted(
            config["weather_years"]
        ):
            raise ValueError(f"Missing or duplicate weather years: {path}")
        if any(float(r["actual_n_applied"]) != n for r in yearly):
            raise ValueError(f"Actual DSSAT N differs from fixed total: {path}")
        losses = []
        for r in yearly:
            try:
                value = float(r["TNLF"])
            except (KeyError, TypeError, ValueError):
                losses = []
                break
            if not math.isfinite(value) or value < 0:
                losses = []
                break
            losses.append(value)
        y = float(best["mean_yield"])
        records.append(
            {
                "applications": k,
                "seed": key[1],
                "weather_years": len(yearly),
                "total_n_kg_ha": n,
                "mean_yield_kg_ha": y,
                "partial_factor_productivity": y / n,
                "mean_leaching_kg_n_ha": float(np.mean(losses)) if losses else "",
                "schedule_doy": json.dumps(schedule),
                "run_directory": str(path.parent),
            }
        )
    if not records:
        raise ValueError("No completed fixed-N runs found.")
    counts = sorted({r["applications"] for r in records})
    seed_sets = [{r["seed"] for r in records if r["applications"] == k} for k in counts]
    if any(s != seed_sets[0] for s in seed_sets):
        raise ValueError("Application counts do not have matching completed seed sets.")
    folder = root / "fixed_n_comparison"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "fixed_n_results.csv", records)
    metrics = [
        ("mean_yield_kg_ha", "yield_vs_applications", "Mean grain yield (kg/ha)"),
        (
            "partial_factor_productivity",
            "pfp_vs_applications",
            "Partial factor productivity (kg grain/kg N)",
        ),
    ]
    if all(r["mean_leaching_kg_n_ha"] != "" for r in records):
        metrics.append(
            (
                "mean_leaching_kg_n_ha",
                "leaching_vs_applications",
                "Mean N leaching (kg N/ha)",
            )
        )
    summary = []
    for k in counts:
        members = [r for r in records if r["applications"] == k]
        row = {
            "applications": k,
            "n_seeds": len(members),
            "total_n_kg_ha": records[0]["total_n_kg_ha"],
        }
        for metric, _, _ in metrics:
            vals = [r[metric] for r in members]
            row[metric + "_mean"] = float(np.mean(vals))
            row[metric + "_sd_between_seeds"] = (
                float(np.std(vals, ddof=1)) if len(vals) > 1 else ""
            )
        summary.append(row)
    write_csv(folder / "fixed_n_summary.csv", summary)
    if not args.no_plots:
        from matplotlib.lines import Line2D

        plt = plotting_backend()
        palette = ["#087e8b", "#db6a35", "#6256a8", "#a13b67", "#607e32"]
        seeds = sorted(seed_sets[0])
        for metric, name, ylabel in metrics:
            fig, ax = plt.subplots(figsize=(11, 6.5))
            fig.subplots_adjust(left=0.13, right=0.97, bottom=0.21, top=0.76)
            for i, seed in enumerate(seeds):
                members = sorted(
                    [r for r in records if r["seed"] == seed],
                    key=lambda r: r["applications"],
                )
                offset = (i - (len(seeds) - 1) / 2) * min(0.07, 0.5 / len(seeds))
                ax.scatter(
                    [r["applications"] + offset for r in members],
                    [r[metric] for r in members],
                    s=85,
                    color=palette[i % len(palette)],
                    edgecolor="white",
                    linewidth=0.8,
                    label=f"Seed {seed}",
                    zorder=3,
                )
            means = [r[metric + "_mean"] for r in summary]
            deviations = [r[metric + "_sd_between_seeds"] or 0 for r in summary]
            ax.errorbar(
                counts,
                means,
                yerr=deviations,
                fmt="D",
                markersize=7,
                color="#192b37",
                markerfacecolor="white",
                linewidth=2,
                capsize=6,
                label="Mean ± SD",
                zorder=4,
            )
            ax.set(
                xticks=counts,
                xlabel="Number of fertilizer applications",
                ylabel=ylabel,
            )
            fig.suptitle(
                f"Fixed total N: {records[0]['total_n_kg_ha']:g} kg/ha | {records[0]['weather_years']} weather years",
                y=0.98,
                fontsize=15,
            )
            ax.set_xlim(min(counts) - 0.5, max(counts) + 0.5)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.925),
                ncol=3,
                frameon=False,
                columnspacing=2,
                labelspacing=0.7,
            )
            fig.text(
                0.13,
                0.045,
                "Each colored dot is one seed's selected schedule. Error bars: sample SD across optimizer seeds.\n"
                "Dates and amounts per application were optimized; total N was held constant.",
                fontsize=10,
                color="#45545c",
            )
            fig.savefig(folder / f"{name}.png", dpi=250, bbox_inches="tight")
            plt.close(fig)
        save_fixed_n_search_history(records, folder, plt)
    print(
        f"Reported {len(records)} completed runs; counts {counts}; seeds {sorted(seed_sets[0])}."
    )
    print(f"Saved: {folder}\nNo DSSAT simulations were rerun.")
    return folder


def main():
    args = make_parser().parse_args()
    if args.mode == "fixed-n-report":
        report_fixed_n(args)
    elif args.mode == "search-report":
        report_search_experiment(args)
    elif args.mode == "objective-report":
        report_objective_comparison(args)
    elif args.mode == "threshold":
        run_threshold_experiment(args)
    elif args.mode == "weather":
        run_weather_inventory(args)
    elif args.mode == "report":
        report_saved_experiment(args)
    else:
        if args.seeds is not None:
            raise SystemExit(
                "--seeds applies to --mode threshold; use --seed for an individual run."
            )
        run_single(args)


if __name__ == "__main__":
    main()
