"""Compare neural network depths for 35-year mean DSSAT yield."""

import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


SEED = 42
EPOCHS = 250
SURROGATE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA = SURROGATE_DIR / "data" / "processed" / "maize_surrogate_all.csv"
STAGE_A_REFERENCE_YIELD = 12593.028571428571
YIELD_LOSS_PCTS = (5, 3, 1)


def predict_yield(model, features, yield_scaler):
    scaled_predictions = model.predict(features).reshape(-1, 1)
    return yield_scaler.inverse_transform(scaled_predictions).ravel()


def train_model(hidden_layers, X_train, y_train_scaled, X_val, y_val, yield_scaler, epochs=EPOCHS):
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        batch_size=32,
        random_state=np.random.RandomState(SEED),
    )
    best_error = float("inf")
    for epoch in range(1, epochs + 1):
        model.partial_fit(X_train, y_train_scaled)
        predictions = predict_yield(model, X_val, yield_scaler)
        validation_mae = mean_absolute_error(y_val, predictions)
        if validation_mae < best_error:
            best_error = validation_mae
            best_model = deepcopy(model)
            best_epoch = epoch
    return best_model, best_epoch, best_error


def format_test_errors(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5
    return f"{name:8}  test MAE {mae:8,.1f}  test RMSE {rmse:8,.1f} kg/ha"


def save_screening_results(
    run_folder, predictions, yield_floor, shortlist_size, near_miss_slots=0,
    yield_buffer=25, model_names=("shallow", "deep")
):
    predictions = predictions.assign(
        dssat_meets_floor=predictions["dssat_mean_yield_kg_ha"] >= yield_floor
    )

    eligible = predictions.loc[predictions["dssat_meets_floor"]]
    best_n = eligible["total_n"].min()
    comparison = []
    summary = [
        f"Yield floor: {yield_floor:.3f} kg/ha | Shortlist limit: {shortlist_size}",
        f"DSSAT reference: {len(eligible)} of {len(predictions)} test schedules meet the floor.",
        f"Lowest N among all qualifying test schedules: {best_n:g} kg N/ha"
        if not eligible.empty else "No test schedule met the DSSAT yield floor.",
    ]
    if near_miss_slots:
        summary.insert(
            1, f"Up to {near_miss_slots} slots reserved for predictions within "
            f"{yield_buffer:g} kg/ha below the floor."
        )

    for name in model_names:
        predicted_column = f"{name}_mean_yield_kg_ha"
        ranked = predictions.sort_values(
            ["total_n", predicted_column, "num_applications"], ascending=[True, False, True]
        )
        predicted_to_pass = ranked[predicted_column] >= yield_floor
        within_buffer = ranked[predicted_column] >= yield_floor - yield_buffer
        near_misses = ranked.loc[~predicted_to_pass & within_buffer].head(near_miss_slots)
        passing_picks = ranked.loc[predicted_to_pass].head(shortlist_size - len(near_misses))
        shortlist = pd.concat([passing_picks, near_misses])
        shortlist.to_csv(run_folder / f"{name}_shortlist.csv", index_label="dataset_row")

        verified = shortlist.loc[shortlist["dssat_meets_floor"]]
        passed_screen = predicted_to_pass | ranked.index.isin(near_misses.index)
        missed = (ranked["dssat_meets_floor"] & ~passed_screen).sum()
        winner = verified.loc[verified["total_n"].idxmin()] if not verified.empty else None
        winner_n = None if winner is None else winner["total_n"]
        comparison.append({
            "yield_floor_kg_ha": yield_floor,
            "model": name,
            "test_schedules_meeting_floor": len(eligible),
            "shortlisted": len(shortlist),
            "near_miss_picks": len(near_misses),
            "near_miss_picks_meeting_floor": int(near_misses["dssat_meets_floor"].sum()),
            "shortlisted_meeting_floor": len(verified),
            "qualifying_schedules_screened_out": missed,
            "best_test_set_n_kg_ha": best_n,
            "lowest_qualifying_shortlist_n_kg_ha": winner_n,
            "dssat_yield_at_lowest_shortlist_n_kg_ha": (
                None if winner is None else winner["dssat_mean_yield_kg_ha"]
            ),
            "extra_n_vs_best_test_schedule_kg_ha": None if winner is None else winner_n - best_n,
        })
        summary.append(
            f"{name.title()}: {len(verified)} of {len(shortlist)} shortlisted schedules "
            f"met the DSSAT floor; {missed} qualifying test schedules were screened out."
        )
        if winner is not None:
            summary.append(
                f"  Lowest qualifying N: {winner['total_n']:g} kg N/ha | "
                f"DSSAT yield: {winner['dssat_mean_yield_kg_ha']:.1f} kg/ha | "
                f"N above test-set reference: {winner['total_n'] - best_n:g} kg N/ha"
            )
        else:
            summary.append("  No shortlisted schedule met the DSSAT yield floor.")

    return summary, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="Maximum training epochs per network")
    parser.add_argument("--include-five-layer", action="store_true",
                        help="Also train an MLP with five hidden layers of 15 neurons each")
    parser.add_argument("--yield-floor", type=float, help="Test one custom floor in kg/ha")
    parser.add_argument("--shortlist-size", type=int, default=10)
    parser.add_argument("--near-miss-slots", type=int, default=0,
                        help="Reserve up to this many shortlist slots for near misses")
    parser.add_argument("--yield-buffer", type=float, default=25,
                        help="Maximum predicted shortfall for a near miss, in kg/ha")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.yield_floor is not None and (
        not np.isfinite(args.yield_floor) or args.yield_floor <= 0
    ):
        parser.error("--yield-floor must be a positive, finite number")
    if args.shortlist_size < 1:
        parser.error("--shortlist-size must be at least 1")
    if not 0 <= args.near_miss_slots <= args.shortlist_size:
        parser.error("--near-miss-slots must be between 0 and --shortlist-size")
    if not np.isfinite(args.yield_buffer) or args.yield_buffer < 0:
        parser.error("--yield-buffer must be a finite, nonnegative number")

    data = pd.read_csv(args.csv)
    X = data.drop(columns="mean_yield")
    y = data["mean_yield"].to_numpy()
    X_train, X_remaining, y_train, y_remaining = train_test_split(
        X, y, test_size=0.30, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_remaining, y_remaining, test_size=0.50, random_state=SEED
    )
    split_summary = (
        f"Training: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}"
    )
    print(split_summary)
    results = [f"Dataset: {args.csv.resolve()}", f"Random seed: {SEED}", split_summary]
    results.append(f"Maximum epochs per model: {args.epochs}")

    test_schedules = X_test.copy()
    test_schedules["dssat_mean_yield_kg_ha"] = y_test

    # Fit both scalers on the training set. Report errors in kg/ha.
    feature_scaler = StandardScaler()
    X_train = feature_scaler.fit_transform(X_train)
    X_val = feature_scaler.transform(X_val)
    X_test = feature_scaler.transform(X_test)
    yield_scaler = StandardScaler()
    y_train_scaled = yield_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    architectures = [("Shallow", (64,)), ("Deep", (20, 20, 20))]
    if args.include_five_layer:
        architectures.append(("FiveLayer", (15, 15, 15, 15, 15)))

    models = {}
    for name, hidden_layers in architectures:
        model, epoch, validation_mae = train_model(
            hidden_layers, X_train, y_train_scaled, X_val, y_val, yield_scaler,
            epochs=args.epochs
        )
        models[name] = model
        parameter_count = sum(weights.size for weights in model.coefs_)
        parameter_count += sum(biases.size for biases in model.intercepts_)
        results.append(f"{name} hidden layers: {hidden_layers} | Parameters: {parameter_count:,}")
        summary = f"{name:8}  epoch {epoch:3}  validation MAE {validation_mae:,.1f} kg/ha"
        results.append(summary)
        print(summary)

    test_results = [format_test_errors("Baseline", y_test, np.full(len(y_test), y_train.mean()))]
    for name, model in models.items():
        predictions = predict_yield(model, X_test, yield_scaler)
        test_schedules[f"{name.lower()}_mean_yield_kg_ha"] = predictions
        test_results.append(format_test_errors(name, y_test, predictions))
    print()
    print("\n".join(test_results))

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    run_folder = SURROGATE_DIR / "results" / args.csv.stem / timestamp
    run_folder.mkdir(parents=True)
    if args.yield_floor is None:
        floors = [(pct, STAGE_A_REFERENCE_YIELD * (1 - pct / 100)) for pct in YIELD_LOSS_PCTS]
    else:
        floors = [(None, args.yield_floor)]

    test_schedules.assign(
        dssat_meets_floor=test_schedules["dssat_mean_yield_kg_ha"] >= floors[0][1]
    ).to_csv(run_folder / "test_predictions.csv", index_label="dataset_row")
    screening_summary = []
    comparison = []
    for loss_pct, floor in floors:
        folder = run_folder if loss_pct in (None, 5) else run_folder / f"loss_{loss_pct}pct"
        folder.mkdir(exist_ok=True)
        heading = "Custom floor" if loss_pct is None else f"{loss_pct}% allowed yield loss"
        summary, rows = save_screening_results(
            folder, test_schedules, floor, args.shortlist_size,
            near_miss_slots=args.near_miss_slots, yield_buffer=args.yield_buffer,
            model_names=tuple(name.lower() for name in models)
        )
        screening_summary.extend([heading, *summary, ""])
        comparison.extend({"allowed_yield_loss_pct": loss_pct, **row} for row in rows)
    pd.DataFrame(comparison).to_csv(run_folder / "screening_comparison.csv", index=False)
    print("\n".join(["", *screening_summary]))
    results_path = run_folder / "results.txt"
    results_path.write_text("\n".join([*results, "", *test_results, "", *screening_summary]) + "\n", encoding="utf-8")
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
