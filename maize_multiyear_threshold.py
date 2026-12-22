"""Optimize one maize nitrogen schedule across weather years and report weather categories.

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
threshold_comparison.png/pdf, weather/weather_years.csv, and weather_report/.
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
            raise ValueError("Use --years all by itself, or provide explicit years/ranges.")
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
            raise ValueError(f"No UKLEyy01.WTH weather files found directly in {folder}.")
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
            invalid = ", ".join(f"{name}={value:g}" for name, value in
                                zip(("SRAD", "TMAX", "TMIN", "RAIN"), values)
                                if not math.isfinite(value) or value <= -90)
            raise ValueError(
                f"Missing/invalid weather in {path}: {code} ({invalid}). "
                f"Repair the source data or explicitly exclude this year with --exclude-years {year}."
            )
        if values[0] < 0 or values[3] < 0 or values[1] < values[2]:
            raise ValueError(
                f"Invalid radiation, rainfall, or temperature in {path}: {code}"
            )
        seen.add(doy)
        records.append({"doy": doy, "SRAD": values[0], "TMAX": values[1],
                        "TMIN": values[2], "RAIN": values[3]})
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
    years = tuple(years) if years is not None else resolve_years(args.years, args.weather_dir, getattr(args, "exclude_years", None))
    if not 1 <= args.weather_start_doy <= args.weather_end_doy <= 365:
        raise ValueError("Use a fixed weather window with 1 <= start DOY <= end DOY <= 365.")
    if not math.isfinite(args.hot_day_threshold) or not math.isfinite(args.dry_day_rain_mm) or args.dry_day_rain_mm <= 0:
        raise ValueError("Hot-day temperature must be finite and the dry-day rainfall cutoff must be positive.")
    folder = Path(args.weather_dir).expanduser().resolve()
    rows, hashes = [], {}
    for year in years:
        path = folder / f"UKLE{year % 100:02d}01.WTH"
        daily = check_weather(path, year)
        season = [row for row in daily if args.weather_start_doy <= row["doy"] <= args.weather_end_doy]
        rain = [row["RAIN"] for row in season]
        rows.append({
            "weather_year": year,
            "weather_start_doy": args.weather_start_doy,
            "weather_end_doy": args.weather_end_doy,
            "weather_window_days": len(season),
            "weather_rain_mm": float(sum(rain)),
            "weather_mean_temp_c": float(np.mean([(row["TMAX"] + row["TMIN"]) / 2 for row in season])),
            "weather_mean_tmax_c": float(np.mean([row["TMAX"] for row in season])),
            "weather_mean_tmin_c": float(np.mean([row["TMIN"] for row in season])),
            "weather_mean_srad_mj_m2_day": float(np.mean([row["SRAD"] for row in season])),
            "weather_hot_days": sum(row["TMAX"] >= args.hot_day_threshold for row in season),
            "weather_dry_days": sum(value < args.dry_day_rain_mm for value in rain),
            "weather_longest_dry_spell_days": longest_true_run(value < args.dry_day_rain_mm for value in rain),
            "weather_heavy_rain_days_20mm": sum(value >= 20 for value in rain),
        })
        hashes[str(year)] = digest(path)
    rain_lower, rain_upper = map(float, np.quantile([row["weather_rain_mm"] for row in rows], [1/3, 2/3]))
    temp_lower, temp_upper = map(float, np.quantile([row["weather_mean_temp_c"] for row in rows], [1/3, 2/3]))
    for row in rows:
        row["rainfall_category"] = classify_tercile(row["weather_rain_mm"], rain_lower, rain_upper, ("dry", "normal", "wet"))
        row["temperature_category"] = classify_tercile(row["weather_mean_temp_c"], temp_lower, temp_upper, ("cool", "typical", "hot"))
    definitions = {
        "classification_years": years,
        "weather_start_doy": args.weather_start_doy,
        "weather_end_doy": args.weather_end_doy,
        "date_policy": "The same fixed DOYs in every year, including leap years.",
        "rainfall_method": "Empirical seasonal-rainfall terciles across the selected classification years; ties stay together.",
        "rainfall_lower_tercile_mm": rain_lower,
        "rainfall_upper_tercile_mm": rain_upper,
        "rainfall_rules": {"dry": "rain < lower boundary", "normal": "lower <= rain <= upper", "wet": "rain > upper boundary"},
        "rainfall_category_meaning": "Relative low/middle/high rainfall for this dataset and window; not a drought diagnosis or an external climate normal.",
        "temperature_method": "Empirical terciles of seasonal mean (TMAX+TMIN)/2.",
        "temperature_lower_tercile_c": temp_lower,
        "temperature_upper_tercile_c": temp_upper,
        "hot_day_tmax_cutoff_c": args.hot_day_threshold,
        "dry_day_rain_cutoff_mm": args.dry_day_rain_mm,
        "longest_dry_spell_policy": "Consecutive days below the rain cutoff within the fixed window; spells are clipped at its boundaries.",
        "weather_sha256": hashes,
        "category_counts": {
            "rainfall": {category: sum(row["rainfall_category"] == category for row in rows) for category in ("dry", "normal", "wet")},
            "temperature": {category: sum(row["temperature_category"] == category for row in rows) for category in ("cool", "typical", "hot")},
        },
        "method_sources": ["https://www.cpc.ncep.noaa.gov/products/predictions/90day/tools.html",
                           "https://www.climdex.org/learn/indices/"],
    }
    return {"years": years, "rows": rows, "by_year": {row["weather_year"]: row for row in rows}, "definitions": definitions}


def save_weather_inventory(folder, context, plt=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "weather_years.csv", context["rows"])
    (folder / "weather_category_definitions.json").write_text(
        json.dumps(context["definitions"], indent=2, allow_nan=False), encoding="utf-8")
    if plt is not None:
        colors = {"dry": "#ce7b31", "normal": "#438d72", "wet": "#397fa9"}
        rows = context["rows"]
        fig, ax = plt.subplots(figsize=(max(9, len(rows)*0.28), 4.7), layout="constrained")
        ax.bar(range(len(rows)), [row["weather_rain_mm"] for row in rows],
               color=[colors[row["rainfall_category"]] for row in rows])
        ax.set_xticks(range(len(rows)), [row["weather_year"] for row in rows], rotation=60)
        ax.axhline(context["definitions"]["rainfall_lower_tercile_mm"], color="#666666", linestyle="--")
        ax.axhline(context["definitions"]["rainfall_upper_tercile_mm"], color="#666666", linestyle="--")
        for category in ("dry", "normal", "wet"):
            ax.bar([], [], color=colors[category], label=f"{category.title()} (n={context['definitions']['category_counts']['rainfall'][category]})")
        ax.set(xlabel="Weather year", ylabel="Rainfall in fixed window (mm)",
               title=f"Rainfall categories | DOY {context['definitions']['weather_start_doy']}–{context['definitions']['weather_end_doy']}")
        ax.legend()
        save_report_figure(fig, folder, "rainfall_by_year", plt)


def save_report_figure(fig, folder, name, plt):
    try:
        for extension in ("png", "pdf"):
            fig.savefig(Path(folder) / f"{name}.{extension}", dpi=250, bbox_inches="tight")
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
def objective_values(mean_yield, total_n, objective, budget, yield_reference=None, loss_pct=None):
    """All DE scores are maximized; threshold feasibility uses the multi-year mean."""
    weighted_score = 0.5 * mean_yield / 13000.0 - 0.5 * total_n / 300.0
    required_yield = None
    feasible = None
    shortfall = None
    if objective == "weighted":
        score = weighted_score
    elif objective == "yield":
        score = mean_yield
    elif objective == "threshold":
        if yield_reference is None or not math.isfinite(yield_reference) or yield_reference <= 0:
            raise ValueError("Threshold optimization requires a positive, finite yield reference.")
        if loss_pct is None or not math.isfinite(loss_pct) or not 0 <= loss_pct < 100:
            raise ValueError("Yield-loss percentages must be finite and in [0,100).")
        required_yield = (1.0 - loss_pct / 100.0) * yield_reference
        shortfall = max(0.0, required_yield - mean_yield)
        feasible = mean_yield >= required_yield - 1e-9
        # Feasible scores range from -budget to -20. Every infeasible score is
        # below -budget-1; smaller shortfalls are preferred among infeasible trials.
        # This avoids the flat -infinity penalty that gives no search guidance.
        score = -float(total_n) if feasible else -(budget + 1.0) - shortfall / required_yield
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


class MultiYearMaizeSimulator:
    def __init__(self, args, simulation_cache=None, weather_context=None):
        self.args = args
        self.years = resolve_years(args.years, args.weather_dir, getattr(args, "exclude_years", None))
        self.weather_context = weather_context if weather_context is not None else build_weather_context(args, self.years)
        if tuple(self.weather_context["years"]) != tuple(self.years):
            raise ValueError("Shared weather categories must use the same weather-year set as this optimization.")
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
        objective_values(0.0, self.max_total_n, args.objective, self.max_total_n,
                         args.yield_reference, args.yield_loss_pct)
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
            }[args.objective],
            "yield_reference": args.yield_reference,
            "yield_loss_pct": args.yield_loss_pct,
            "required_mean_yield": ((1 - args.yield_loss_pct / 100) * args.yield_reference
                                    if args.objective == "threshold" else None),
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
            row["year_score"] = (row["weighted_year_score"] if self.args.objective == "weighted"
                                 else row["HARWT"] if self.args.objective == "yield" else None)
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
            **objective_values(float(np.mean(yields)), total_n, self.args.objective,
                               self.max_total_n, self.args.yield_reference, self.args.yield_loss_pct),
            "per_year": yearly,
        }
        self.evaluation_calls += 1
        evaluation_id = self.evaluation_calls
        write_csv(
            self.output_dir / "candidate_results.csv",
            [
                {
                    "evaluation_id": evaluation_id,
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
        if self.best_result is None or selection_key(result) > selection_key(self.best_result):
            self.best_score = result["score"]
            self.best_result = result
            self.save_best(result)
        status = (f" | meets threshold: {result['meets_yield_threshold']}"
                  if self.args.objective == "threshold" else "")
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
            order = sorted(
                range(len(results)), key=lambda i: selection_key(results[i]), reverse=True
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
        if any(not math.isclose(a["HARWT"], b["HARWT"], rel_tol=0, abs_tol=1e-6)
               for a, b in zip(verified["per_year"], best["per_year"])):
            raise RuntimeError("Best schedule rerun changed its yearly yields. Check DSSAT inputs/settings.")
        if args.objective == "threshold" and not verified["meets_yield_threshold"]:
            raise RuntimeError("No acceptable schedule found; the saved checkpoint is infeasible.")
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
            for extension in ("png", "pdf"):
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
        table_rows.extend([
            ["Allowed mean-yield loss", f"{result['yield_loss_pct']:g}%"],
            ["Required mean yield (kg/ha)", f"{result['required_mean_yield']:,.1f}"],
            ["Meets mean-yield threshold", str(result["meets_yield_threshold"])],
        ])
    fig, ax = plt.subplots(figsize=(9, 4.9 + 0.4 * max(0, len(table_rows) - 9)), layout="constrained")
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
            key = ((score, float(row["mean_yield"])) if simulator.args.objective == "threshold"
                   else (score,))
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
            ax.axhline(result["required_mean_yield"], color="black", linestyle="--",
                       label=f"Required mean yield ({100 - result['yield_loss_pct']:g}% of reference)")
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
            handle.write("Threshold applies to the multi-year mean, not each year's individual yield.\n"
                         "Acceptable schedules are ranked by least planned N; exact N ties use higher mean yield.\n"
                         "Selection score is -N for acceptable candidates; infeasible candidates receive lower scores ranked by yield shortfall.\n"
                         "Threshold scores should not be compared with weighted-objective or yield-only scores.\n")
    return folder
def save_weather_evaluation(folder, selected_runs, reference_result, context, plt=None):
    """Describe the SAME selected schedules by weather; no category-specific optimization."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_weather_inventory(folder, context, plt)
    reference_by_year = {int(row["weather_year"]): row["HARWT"] for row in reference_result["per_year"]}
    yearly_rows = []
    for run in selected_runs:
        result = run["result"]
        for observed in result["per_year"]:
            year = int(observed["weather_year"])
            if year not in context["by_year"] or year not in reference_by_year:
                raise ValueError(f"Classification/reference data do not include saved weather year {year}.")
            reference_yield = reference_by_year[year]
            yearly_rows.append({
                "yield_loss_pct": run["yield_loss_pct"], "seed": run["seed"],
                "planned_n_kg_ha": result["total_n"], "applications": result["num_applications"],
                **observed, **context["by_year"][year],
                "reference_schedule_yield_this_year_kg_ha": reference_yield,
                "paired_year_yield_retained_pct": (100 * observed["HARWT"] / reference_yield if reference_yield > 0 else None),
            })
    write_csv(folder / "selected_schedule_yearly.csv", yearly_rows)
    grouped = []
    dimensions = {"rainfall_category": ("dry", "normal", "wet"),
                  "temperature_category": ("cool", "typical", "hot")}
    for run in selected_runs:
        run_rows = [row for row in yearly_rows if row["yield_loss_pct"] == run["yield_loss_pct"] and row["seed"] == run["seed"]]
        for dimension, categories in dimensions.items():
            for category in categories:
                members = [row for row in run_rows if row[dimension] == category]
                yields = [row["HARWT"] for row in members]
                reference_yields = [row["reference_schedule_yield_this_year_kg_ha"] for row in members]
                leaching = [row["TNLF"] for row in members if row.get("TNLF") is not None]
                mean_yield = float(np.mean(yields)) if yields else None
                mean_reference = float(np.mean(reference_yields)) if yields else None
                grouped.append({
                    "yield_loss_pct": run["yield_loss_pct"], "seed": run["seed"],
                    "category_dimension": dimension, "weather_category": category,
                    "classification_year_count": sum(row[dimension] == category for row in context["rows"]),
                    "n_evaluated_weather_years": len(members),
                    "evaluated_weather_years": ",".join(str(row["weather_year"]) for row in members),
                    "planned_n_kg_ha": run["result"]["total_n"],
                    "mean_yield_kg_ha": mean_yield,
                    "yield_sd_across_weather_years_kg_ha": float(np.std(yields, ddof=1)) if len(yields) > 1 else None,
                    "minimum_year_yield_kg_ha": min(yields) if yields else None,
                    "mean_reference_schedule_yield_kg_ha": mean_reference,
                    "category_mean_yield_retained_pct": (100 * mean_yield / mean_reference if mean_reference is not None and mean_reference > 0 else None),
                    "mean_leached_n_kg_ha": float(np.mean(leaching)) if leaching else None,
                    "n_years_with_leaching_output": len(leaching),
                })
    write_csv(folder / "weather_category_summary.csv", grouped)
    # Choose one already-evaluated schedule per tolerance for clear category plots.
    # Keep every seed's outcomes in the CSVs, without pooling seeds as extra years.
    best_runs = []
    for pct in sorted({run["yield_loss_pct"] for run in selected_runs}):
        candidates = [run for run in selected_runs if run["yield_loss_pct"] == pct]
        best_runs.append(min(candidates, key=lambda run: (run["result"]["total_n"], -run["result"]["mean_yield"], run["seed"])))
    write_csv(folder / "selected_for_weather_plots.csv", [{
        "yield_loss_pct": run["yield_loss_pct"], "seed": run["seed"],
        "planned_n_kg_ha": run["result"]["total_n"],
        "mean_yield_kg_ha": run["result"]["mean_yield"],
        "schedule_doy": json.dumps(run["result"]["schedule_doy"]),
        "run_directory": run["run_directory"],
    } for run in best_runs])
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
        encoding="utf-8")
    if plt is None:
        return folder
    n_panels = len(best_runs)
    all_yields = [row["HARWT"] for row in yearly_rows]
    yield_span = max(max(all_yields) - min(all_yields), 100.0)
    yield_limits = (max(0.0, min(all_yields) - 0.10 * yield_span), max(all_yields) + 0.15 * yield_span)
    for dimension, categories in dimensions.items():
        fig, axes = plt.subplots(1, n_panels, figsize=(max(6, 4*n_panels), 4.8), sharey=True,
                                 squeeze=False, layout="constrained")
        for ax, run in zip(axes.flat, best_runs):
            members = [row for row in yearly_rows if row["yield_loss_pct"] == run["yield_loss_pct"] and row["seed"] == run["seed"]]
            data = [[row["HARWT"] for row in members if row[dimension] == category] for category in categories]
            boxes = ax.boxplot(data, patch_artist=True, showfliers=False)
            palette = (("#e0a56f", "#8fbca4", "#83afd0") if dimension == "rainfall_category"
                       else ("#83afd0", "#8fbca4", "#e0a56f"))
            for box, color in zip(boxes["boxes"], palette):
                box.set_facecolor(color)
            for index, values in enumerate(data, 1):
                if values:
                    ax.scatter(index + np.linspace(-0.12, 0.12, len(values)), values, color="#333333", s=16, alpha=0.65, zorder=3)
            ax.set_xticks(range(1, 4), [f"{category.title()}\n(n={len(values)})" for category, values in zip(categories, data)])
            ax.set(title=f"{run['yield_loss_pct']:g}% allowed loss | Seed {run['seed']}\nN: {run['result']['total_n']} kg/ha",
                   xlabel="Rainfall category" if dimension == "rainfall_category" else "Temperature category",
                   ylim=yield_limits)
            ax.grid(axis="y", alpha=0.2)
        axes[0, 0].set_ylabel("Simulated grain yield (kg/ha)")
        fig.suptitle("Selected schedules: yield distributions across weather years", fontsize=13)
        save_report_figure(fig, folder, f"yield_by_{dimension}", plt)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), layout="constrained")
    metrics = [("weather_rain_mm", "Rainfall in fixed window (mm)"),
               ("weather_longest_dry_spell_days", "Longest dry spell in window (days)"),
               ("weather_hot_days", f"Days with TMAX ≥ {context['definitions']['hot_day_tmax_cutoff_c']:g} °C")]
    for run, color in zip(best_runs, plt.cm.viridis(np.linspace(0.15, 0.85, len(best_runs)))):
        members = [row for row in yearly_rows if row["yield_loss_pct"] == run["yield_loss_pct"] and row["seed"] == run["seed"]]
        for ax, (metric, label) in zip(axes, metrics):
            ax.scatter([row[metric] for row in members], [row["HARWT"] for row in members],
                       color=color, s=30, alpha=0.7, label=f"{run['yield_loss_pct']:g}% loss (seed {run['seed']})")
            ax.set(xlabel=label, ylabel="Grain yield (kg/ha)")
            ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Selected schedules: yield and weather conditions", fontsize=13)
    save_report_figure(fig, folder, "yield_vs_weather_metrics", plt)
    # Mixed conditions: dry/hot and wet/cool may differ despite the same rainfall label.
    fig, axes = plt.subplots(1, n_panels, figsize=(max(6, 4.1*n_panels), 4.6), squeeze=False, layout="constrained")
    for ax, run in zip(axes.flat, best_runs):
        members = [row for row in yearly_rows if row["yield_loss_pct"] == run["yield_loss_pct"] and row["seed"] == run["seed"]]
        matrix = np.full((3, 3), np.nan)
        counts = np.zeros((3, 3), dtype=int)
        for i, rainfall in enumerate(dimensions["rainfall_category"]):
            for j, temperature in enumerate(dimensions["temperature_category"]):
                values = [row["HARWT"] for row in members if row["rainfall_category"] == rainfall and row["temperature_category"] == temperature]
                counts[i, j] = len(values)
                if values:
                    matrix[i, j] = float(np.mean(values))
        im = ax.imshow(np.ma.masked_invalid(matrix), cmap="viridis", vmin=min(all_yields), vmax=max(all_yields) if max(all_yields) > min(all_yields) else min(all_yields)+1)
        for i in range(3):
            for j in range(3):
                text = f"{matrix[i,j]:,.0f}\nn={counts[i,j]}" if counts[i,j] else "No years"
                color = "white" if counts[i,j] and matrix[i,j] < (min(all_yields)+max(all_yields))/2 else "black"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)
        ax.set_xticks(range(3), ["Cool", "Typical", "Hot"])
        ax.set_yticks(range(3), ["Dry", "Normal", "Wet"])
        ax.set(xlabel="Temperature category", ylabel="Rainfall category", title=f"{run['yield_loss_pct']:g}% loss | Seed {run['seed']}")
    fig.colorbar(im, ax=list(axes.flat), label="Mean grain yield (kg/ha)", shrink=0.8)
    save_report_figure(fig, folder, "yield_by_rainfall_and_temperature", plt)
    return folder


def run_weather_inventory(args):
    context = build_weather_context(args)
    years = context["years"]
    label = f"{years[0]}-{years[-1]}_{len(years)}yrs"
    folder = Path(args.output_dir).resolve() / (
        f"weather_{label}_doy{args.weather_start_doy}-{args.weather_end_doy}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    save_weather_inventory(folder, context, None if args.no_plots else plotting_backend())
    print(f"Weather years ({len(years)}): {list(years)}")
    print(f"Classification window: DOY {args.weather_start_doy}–{args.weather_end_doy}")
    print("Rainfall category counts:", context["definitions"]["category_counts"]["rainfall"])
    print("Temperature category counts:", context["definitions"]["category_counts"]["temperature"])
    print(f"Saved weather inventory: {folder}\nNo DSSAT simulations were run.")
    return folder


def saved_run_path(experiment_dir, stored_path, pattern):
    path = Path(stored_path)
    if (path / "best.json").is_file():
        return path
    matches = [path for path in Path(experiment_dir).glob(pattern) if (path / "best.json").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely locate a saved run in {experiment_dir}: {pattern}")
    return matches[0]


def report_saved_experiment(args):
    if not args.experiment_dir:
        raise ValueError("--mode report requires --experiment-dir pointing to a saved threshold experiment.")
    root = Path(args.experiment_dir).expanduser().resolve()
    reference = json.loads((root / "yield_reference.json").read_text(encoding="utf-8"))
    context = build_weather_context(args)
    # Classification can use all historical years even when the saved experiment
    # evaluated only a subset. Verify unchanged weather for each evaluated year.
    for year in reference["weather_years"]:
        if year not in context["by_year"]:
            raise ValueError(f"--years must include saved experiment year {year}; use --years all.")
        expected = reference.get("inputs", {}).get("weather_sha256", {}).get(str(year))
        if expected is None or context["definitions"]["weather_sha256"][str(year)] != expected:
            raise ValueError(f"Weather for {year} does not match the saved experiment inputs.")
    reference_path = saved_run_path(root, reference["reference_run"],
                                   f"reference_runs/optimize_yield_seed{reference['reference_seed']}_*")
    reference_result = json.loads((reference_path / "best.json").read_text(encoding="utf-8"))
    with (root / "threshold_summary.csv").open(newline="", encoding="utf-8-sig") as handle:
        summaries = list(csv.DictReader(handle))
    selected = []
    for row in summaries:
        pct, seed = float(row["yield_loss_pct"]), int(row["seed"])
        path = saved_run_path(root, row["run_directory"], f"loss_{pct:g}pct/optimize_threshold_loss{pct:g}pct_seed{seed}_*")
        result = json.loads((path / "best.json").read_text(encoding="utf-8"))
        selected.append({"yield_loss_pct": pct, "seed": seed, "result": result, "run_directory": str(path)})
    if not selected:
        raise ValueError("No completed threshold runs found in threshold_summary.csv.")
    folder = root / (f"weather_report_doy{args.weather_start_doy}-{args.weather_end_doy}_"
                     + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    save_weather_evaluation(folder, selected, reference_result, context,
                            None if args.no_plots else plotting_backend())
    print(f"Classification uses {len(context['years'])} weather years; saved schedules use {len(reference['weather_years'])} weather years.")
    print(f"Saved weather report: {folder}\nNo DSSAT simulations were rerun.")
    return folder


def make_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mode", choices=["prepare", "test", "optimize", "threshold", "weather", "report"], default="test"
    )
    parser.add_argument("--objective", choices=["weighted", "yield"], default="weighted",
                        help="Objective for an individual test/optimize run; threshold mode sets both stages automatically.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Threshold experiment seeds for both stages; defaults to --seed if omitted.")
    parser.add_argument("--yield-loss-pcts", nargs="+", type=float, default=[1.0, 3.0, 5.0],
                        help="Allowed percentage reductions from ONE shared best-found mean yield.")
    parser.add_argument("--reference-population", type=int, default=None,
                        help="Stage A population; defaults to --population.")
    parser.add_argument("--reference-generations", type=int, default=None,
                        help="Stage A generations; defaults to --generations.")
    parser.add_argument("--reference-seeds", nargs="+", type=int, default=None,
                        help="Stage A seeds; defaults to the Stage B seed list.")
    parser.add_argument("--weather-start-doy", type=int, default=121,
                        help="Fixed weather-classification window start (default: DOY 121).")
    parser.add_argument("--weather-end-doy", type=int, default=273,
                        help="Fixed weather-classification window end (default: DOY 273).")
    parser.add_argument("--hot-day-threshold", type=float, default=30.0,
                        help="Count days with TMAX >= this temperature in Celsius; diagnostic only.")
    parser.add_argument("--dry-day-rain-mm", type=float, default=1.0,
                        help="Dry-day definition: rainfall below this many mm/day.")
    parser.add_argument("--experiment-dir", default=None,
                        help="Saved threshold experiment to categorize in --mode report, without rerunning DSSAT.")
    parser.set_defaults(yield_reference=None, yield_loss_pct=None)
    parser.add_argument("--years", nargs="+", default=["2021", "2022", "2023"],
                        help="Explicit years/ranges, or all to discover UKLEyy01.WTH files in --weather-dir.")
    parser.add_argument("--exclude-years", nargs="+", default=None,
                        help="Explicit years/ranges to omit from --years, e.g. --years all --exclude-years 2025.")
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
def run_single(args, simulation_cache=None, warm_start_schedules=(), weather_context=None):
    plt = plotting_backend() if args.mode != "prepare" and not args.no_plots else None
    started = time.perf_counter()
    simulator = MultiYearMaizeSimulator(args, simulation_cache=simulation_cache, weather_context=weather_context)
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
        print(f"Shared yield reference: {args.yield_reference:.3f} kg/ha | "
              f"Allowed mean-yield loss: {args.yield_loss_pct:g}% | "
              f"Required mean yield: {(1 - args.yield_loss_pct / 100) * args.yield_reference:.3f} kg/ha",
              flush=True)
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
        result = simulator.evolutionary_search(warm_start_schedules=warm_start_schedules)
    print("\nSelected schedule (DOY, kg N/ha):", result["schedule_doy"])
    for row in result["per_year"]:
        print(f"  {row['weather_year']}: yield {row['HARWT']:.1f}")
    print(
        f"Mean yield: {result['mean_yield']:.1f} kg/ha | N: {result['total_n']} kg/ha"
    )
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
            folder = save_visualizations(simulator, result, plt)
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
    reference_seeds = list(args.reference_seeds) if args.reference_seeds is not None else list(seeds)
    reference_population = args.reference_population if args.reference_population is not None else args.population
    reference_generations = args.reference_generations if args.reference_generations is not None else args.generations
    pcts = sorted(args.yield_loss_pcts)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct optimizer seeds.")
    if not reference_seeds or len(set(reference_seeds)) != len(reference_seeds):
        raise ValueError("Provide distinct reference optimizer seeds.")
    if reference_population < 4 or reference_generations < 1:
        raise ValueError("Stage A requires reference population >=4 and reference generations >=1.")
    if not pcts or len(set(pcts)) != len(pcts) or any(
        not math.isfinite(pct) or not 0 <= pct < 100 for pct in pcts
    ):
        raise ValueError("Provide distinct, finite yield-loss percentages in [0,100).")
    if (args.population < 4 or args.generations < 1 or not 0 <= args.CR <= 1
            or not 0 < args.F <= 2):
        raise ValueError("Use population >=4, generations >=1, CR in [0,1], F in (0,2].")
    years = resolve_years(args.years, args.weather_dir, getattr(args, "exclude_years", None))
    weather_context = build_weather_context(args, years)
    if not args.no_plots:
        plotting_backend()
    label = str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}_{len(years)}yrs"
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
    maximum_batches = (len(reference_seeds) * (reference_population * (reference_generations + 1) + 1)
                       + len(seeds) * len(pcts) * (args.population * (args.generations + 1) + 1))
    print(f"Threshold experiment: {experiment_dir}\n"
          f"Years ({len(years)}): {list(years)}\n"
          f"Stage A: {len(reference_seeds)} yield searches, population {reference_population}, generations {reference_generations}.\n"
          f"Stage B: {len(seeds) * len(pcts)} nitrogen searches, population {args.population}, generations {args.generations}.\n"
          f"At most {maximum_batches} DSSAT batches / {maximum_batches * len(years)} yearly simulations before cache savings.\n"
          "All runs execute serially in one DSSAT runtime; cached simulation outputs are rescored for each objective.",
          flush=True)
    save_weather_inventory(experiment_dir / "weather", weather_context,
                           None if args.no_plots else plotting_backend())
    for seed in reference_seeds:
        stage_args = copy.deepcopy(args)
        stage_args.mode = "optimize"
        stage_args.objective = "yield"
        stage_args.seed = seed
        stage_args.population = reference_population
        stage_args.generations = reference_generations
        stage_args.output_dir = str(experiment_dir / "reference_runs")
        simulator, result = run_single(stage_args, simulation_cache=shared_cache, weather_context=weather_context)
        reference_runs.append((simulator, result))
    reference_simulator, reference_result = max(reference_runs, key=lambda pair: pair[1]["mean_yield"])
    yield_reference = reference_result["mean_yield"]
    if yield_reference <= 0:
        raise RuntimeError("Stage A found no positive mean yield; no percentage threshold can be defined.")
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
        "thresholds": [{"yield_loss_pct": pct, "required_mean_yield": (1 - pct / 100) * yield_reference}
                       for pct in pcts],
        "inputs": {key: reference_simulator.run_metadata[key]
                   for key in ("template_sha256", "weather_sha256", "executable_sha256", "script_sha256")},
        "reference_runs": [{"seed": sim.args.seed, "mean_yield": res["mean_yield"],
                            "total_n": res["total_n"], "run_directory": str(sim.output_dir)}
                           for sim, res in reference_runs],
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
            schedule for schedule, yearly in initialization_pool.items()
            if float(np.mean([row["HARWT"] for row in yearly])) >= required_yield - 1e-9
        ]
        feasible_schedules.sort(key=lambda schedule: (
            sum(n for day, n in schedule),
            -float(np.mean([row["HARWT"] for row in initialization_pool[schedule]])),
            schedule,
        ))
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
            simulator, result = run_single(stage_args, simulation_cache=shared_cache,
                                           warm_start_schedules=starts, weather_context=weather_context)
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
                "observed_mean_yield_loss_pct": 100 * (1 - result["mean_yield"] / yield_reference),
                "total_n_kg_ha": result["total_n"],
                "applications": result["num_applications"],
                "yield_sd_across_weather_years_kg_ha": result["std_yield_across_weather_years"],
                "minimum_year_yield_kg_ha": result["min_yield"],
                "score": result["score"],
                "dssat_batches": simulator.batch_calls,
                "cache_hits": simulator.cache_hits,
                "schedule_doy": json.dumps(result["schedule_doy"]),
                "run_directory": str(simulator.output_dir),
            }
            summaries.append(summary)
            selected_runs.append({"yield_loss_pct": pct, "seed": seed, "result": result,
                                  "run_directory": str(simulator.output_dir)})
            write_csv(experiment_dir / "threshold_summary.csv", summaries)
    highest_observed_yield = max(float(np.mean([row["HARWT"] for row in yearly]))
                                 for yearly in shared_cache.values())
    experiment_report = {
        "arguments": vars(args), "weather_years": years, "seeds": seeds,
        "reference_seeds": reference_seeds, "reference_population": reference_population,
        "reference_generations": reference_generations,
        "yield_loss_pcts": pcts, "yield_reference": yield_reference,
        "highest_mean_yield_observed": highest_observed_yield,
        "higher_yield_found_during_stage_b": highest_observed_yield > yield_reference + 1e-6,
        "reference_policy": "Frozen before Stage B; it does not move during or between tolerance searches.",
        "unique_schedules_simulated": len(shared_cache),
        "total_dssat_batches_including_verification": sum(sim.batch_calls for sim in all_runs),
        "total_single_year_simulations_including_verification": sum(sim.batch_calls for sim in all_runs) * len(years),
        "total_dssat_seconds": sum(sim.batch_seconds for sim in all_runs),
    }
    (experiment_dir / "experiment_report.json").write_text(
        json.dumps(experiment_report, indent=2, allow_nan=False), encoding="utf-8"
    )
    if experiment_report["higher_yield_found_during_stage_b"]:
        print(f"Stage B encountered a higher mean yield ({highest_observed_yield:.1f}) than the fixed "
              f"Stage A reference ({yield_reference:.1f}). The reference was kept fixed for this comparison. "
              "For a stronger reference, increase the Stage A search effort and rerun the full experiment.", flush=True)
    if not args.no_plots:
        save_threshold_comparison(experiment_dir, summaries, plotting_backend())
    save_weather_evaluation(experiment_dir / "weather_report", selected_runs,
                            reference_result, weather_context, None if args.no_plots else plotting_backend())
    print("\nThreshold comparison (all results must meet the shared mean-yield threshold):")
    for row in summaries:
        print(f"  loss {row['yield_loss_pct']:g}% | seed {row['seed']} | "
              f"mean yield {row['mean_yield_kg_ha']:.1f} | N {row['total_n_kg_ha']} | "
              f"retained yield {row['retained_mean_yield_pct']:.2f}%")
    print(f"Saved experiment: {experiment_dir}", flush=True)
    return experiment_dir, summaries


def save_threshold_comparison(folder, summaries, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for seed in sorted({row["seed"] for row in summaries}):
        values = sorted((row for row in summaries if row["seed"] == seed), key=lambda row: row["yield_loss_pct"])
        x = [row["yield_loss_pct"] for row in values]
        axes[0].plot(x, [row["total_n_kg_ha"] for row in values], marker="o", label=f"Seed {seed}")
        axes[1].plot(x, [row["retained_mean_yield_pct"] for row in values], marker="o", label=f"Seed {seed}")
    pcts = sorted({row["yield_loss_pct"] for row in summaries})
    axes[1].plot(pcts, [100 - pct for pct in pcts], color="black", linestyle="--", label="Required minimum")
    axes[0].set(xlabel="Allowed mean-yield loss (%)", ylabel="Total nitrogen applied (kg N/ha)", title="Nitrogen selected at each tolerance", xticks=pcts)
    axes[1].set(xlabel="Allowed mean-yield loss (%)", ylabel="Mean yield retained (% of reference)", title="Yield relative to the shared reference", xticks=pcts)
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    try:
        for extension in ("png", "pdf"):
            fig.savefig(folder / f"threshold_comparison.{extension}", dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def main():
    args = make_parser().parse_args()
    if args.mode == "threshold":
        run_threshold_experiment(args)
    elif args.mode == "weather":
        run_weather_inventory(args)
    elif args.mode == "report":
        report_saved_experiment(args)
    else:
        if args.seeds is not None:
            raise SystemExit("--seeds applies to --mode threshold; use --seed for an individual run.")
        run_single(args)
if __name__ == "__main__":
    main()
