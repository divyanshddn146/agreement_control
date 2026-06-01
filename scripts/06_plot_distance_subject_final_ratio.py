from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt


DISTANCE_ORDER = ["short", "medium", "long", "extra_long"]

MODEL_LABELS = {
    "phi2": "Phi-2",
    "llama32_3b": "Llama-3.2-3B",
    "qwen25_3b": "Qwen2.5-3B",
}

MODEL_ORDER = ["phi2", "llama32_3b", "qwen25_3b"]


def load_csvs(paths):
    dfs = []

    for p in paths:
        p = Path(p)

        if p.is_dir():
            ratio_csvs = sorted(p.glob("distance_steering_ratios_*.csv"))
            summary_csvs = sorted(p.glob("distance_steering_summary_*.csv"))

            # Prefer ratio files. Only use summary files if ratio files do not exist.
            if ratio_csvs:
                csvs = ratio_csvs
                print(f"[info] using ratio CSVs from: {p}")
            elif summary_csvs:
                csvs = summary_csvs
                print(f"[info] using summary CSVs from: {p}")
            else:
                csvs = []
                print(f"[warn] no matching distance steering CSV files found in directory: {p}")

            for csv_file in csvs:
                print(f"[load] {csv_file}")
                dfs.append(pd.read_csv(csv_file))

        else:
            print(f"[load] {p}")
            dfs.append(pd.read_csv(p))

    if not dfs:
        raise ValueError("No CSVs were loaded.")

    return pd.concat(dfs, ignore_index=True)


def normalize_df(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Case 1: already ratio files
    if {"model_tag", "distance_bucket", "subject_effect", "final_effect"}.issubset(df.columns):
        df["model_tag"] = df["model_tag"].astype(str).str.strip()
        df["distance_bucket"] = df["distance_bucket"].astype(str).str.strip().str.lower()
        df["subject_final_ratio"] = df["subject_effect"] / df["final_effect"]
        return df[["model_tag", "distance_bucket", "subject_effect", "final_effect", "subject_final_ratio"]]

    # Case 2: summary files with subject/final rows
    required = ["model_tag", "distance_bucket", "position", "real_mean"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Need either summary CSVs with {required}, or ratio CSVs with "
            f"model_tag,distance_bucket,subject_effect,final_effect."
        )

    df["model_tag"] = df["model_tag"].astype(str).str.strip()
    df["distance_bucket"] = df["distance_bucket"].astype(str).str.strip().str.lower()
    df["position"] = df["position"].astype(str).str.strip().str.lower()

    if "layers" in df.columns:
        df["layers"] = df["layers"].astype(str).str.strip()

    return df


def build_ratio_table(df, layers_filter="1+"):
    work = df.copy()

    # If already ratio table, just clean/order it.
    if "subject_final_ratio" in work.columns and "position" not in work.columns:
        ratio_df = work.copy()
        ratio_df["distance_bucket"] = pd.Categorical(
            ratio_df["distance_bucket"],
            categories=DISTANCE_ORDER,
            ordered=True,
        )
        ratio_df = ratio_df.sort_values(["model_tag", "distance_bucket"]).reset_index(drop=True)
        return ratio_df

    # If layers column exists, keep only requested layer setting.
    if "layers" in work.columns and layers_filter is not None:
        work = work[work["layers"] == layers_filter].copy()
        print(f"[info] after layers filter ({layers_filter}): {len(work)} rows")

    # Keep only subject/final rows.
    work = work[work["position"].isin(["subject", "final"])].copy()

    if work.empty:
        raise ValueError("No rows left after filtering to subject/final positions.")

    # If duplicates exist, average them.
    agg = (
        work.groupby(["model_tag", "distance_bucket", "position"], as_index=False)["real_mean"]
        .mean()
    )

    pivot = agg.pivot_table(
        index=["model_tag", "distance_bucket"],
        columns="position",
        values="real_mean",
        aggfunc="mean",
    ).reset_index()

    if "subject" not in pivot.columns or "final" not in pivot.columns:
        raise ValueError("Need both subject and final rows for each model/distance.")

    pivot = pivot.rename(columns={"subject": "subject_effect", "final": "final_effect"})
    pivot["subject_final_ratio"] = pivot["subject_effect"] / pivot["final_effect"]

    pivot["distance_bucket"] = pd.Categorical(
        pivot["distance_bucket"],
        categories=DISTANCE_ORDER,
        ordered=True,
    )

    pivot = pivot.sort_values(["model_tag", "distance_bucket"]).reset_index(drop=True)
    return pivot


def save_ratio_csv(ratio_df, outdir):
    out_csv = outdir / "distance_subject_final_ratio.csv"
    ratio_df.to_csv(out_csv, index=False)
    print(f"[saved] {out_csv}")


def plot_ratio(ratio_df, outdir):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Plot in fixed model order.
    for model_tag in MODEL_ORDER:
        subdf = ratio_df[ratio_df["model_tag"] == model_tag].copy()
        if subdf.empty:
            continue

        subdf = subdf.sort_values("distance_bucket")
        ax.plot(
            subdf["distance_bucket"].astype(str),
            subdf["subject_final_ratio"],
            marker="o",
            linewidth=2.5,
            markersize=7,
            label=MODEL_LABELS.get(model_tag, model_tag),
        )

    # Plot any extra models not in MODEL_ORDER.
    for model_tag, subdf in ratio_df.groupby("model_tag"):
        if model_tag in MODEL_ORDER:
            continue

        subdf = subdf.sort_values("distance_bucket")
        ax.plot(
            subdf["distance_bucket"].astype(str),
            subdf["subject_final_ratio"],
            marker="o",
            linewidth=2.5,
            markersize=7,
            label=MODEL_LABELS.get(model_tag, model_tag),
        )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.5,
        color="black",
        alpha=0.7,
    )

    ax.set_title("Source-vs-final agreement control across distance", fontsize=16)
    ax.set_xlabel("Distance bucket", fontsize=13)
    ax.set_ylabel("Subject / final steering effect ratio", fontsize=13)

    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12, frameon=True)

    # Small annotation explaining the threshold.
    ax.text(
        0.01,
        1.03,
        "ratio > 1: stronger subject/source control",
        transform=ax.get_yaxis_transform(),
        fontsize=10,
        va="bottom",
        alpha=0.8,
    )

    plt.tight_layout()

    out_png = outdir / "fig_distance_subject_final_ratio.png"
    out_pdf = outdir / "fig_distance_subject_final_ratio.pdf"

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="CSV files and/or directories containing distance steering summary/ratio CSV files",
    )

    parser.add_argument(
        "--outdir",
        type=str,
        default="ratio_plot_outputs",
        help="output directory",
    )

    parser.add_argument(
        "--layers",
        type=str,
        default="1+",
        help='layers value to keep, default "1+". Use NONE to disable filtering.',
    )

    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_csvs(args.inputs)
    df = normalize_df(df)

    layers_filter = None if args.layers.upper() == "NONE" else args.layers
    ratio_df = build_ratio_table(df, layers_filter=layers_filter)

    print("\n=== SUBJECT / FINAL RATIO TABLE ===")
    print(
        ratio_df[
            [
                "model_tag",
                "distance_bucket",
                "subject_effect",
                "final_effect",
                "subject_final_ratio",
            ]
        ].to_string(index=False)
    )

    save_ratio_csv(ratio_df, outdir)
    plot_ratio(ratio_df, outdir)


if __name__ == "__main__":
    main()