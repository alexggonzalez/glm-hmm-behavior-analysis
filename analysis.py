import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import ttest_ind
from scipy.stats import ttest_rel




# =========================================
# CONFIGURATION
# =========================================

RESPONSE_WINDOW_SEC = "constant"
TARGET_FILENAME = "glm_hmm_export_all_trials.csv" 

# Root directory holding per-session subfolders
root_dir = Path("data").expanduser()




# =========================================
# MASTER TABLE
# =========================================

data = pd.DataFrame({
    "session": [],
    "engaged_mean_performance": [],
    "engaged_lick_ratio": [],
    "engaged_lick_rate": [],
    "engaged_response_time": [],
    "disengaged_mean_performance": [],
    "disengaged_lick_ratio": [],
    "disengaged_lick_rate": [],
    "disengaged_response_time": [],
    "t_acc": [], "p_acc": [],
    "t_rt":  [], "p_rt":  [],
    "t_lr":  [], "p_lr":  [],
    "n_trials": [], "n_engaged": [], "n_disengaged": []
})




# =========================================
# HELPERS
# =========================================

def dominant_ratio(left, right, pretty=True):
    left = float(left)
    right = float(right)
    if left + right == 0:
        return np.nan, "none", "—"
    if left >= right:
        side = "L"
        ratio = left / right if right != 0 else np.inf
    else:
        side = "R"
        ratio = right / left if left != 0 else np.inf
    ratio_str = "∞:1" if not np.isfinite(ratio) else f"{ratio:.2f}:1" if pretty else ratio
    return ratio, side, ratio_str

def per_trial_lick_rates(block: pd.DataFrame) -> pd.Series:
    # licks per second: total licks / (2.5 + RT)
    total = block["lickNumL"].fillna(0) + block["lickNumR"].fillna(0)
    remain = 2.5 + (block["RT"].fillna(0) / 1000.0)  # RT is in ms → convert to seconds
    valid = (total > 0) & (remain > 0)
    rates = total[valid] / remain[valid]
    return rates.astype(float)

def p_to_stars(p):
    if pd.isna(p):
        return "ns"
    if p < 0.0001: return "****" 
    if p < 0.001:  return "***"
    if p < 0.01:   return "**"
    if p < 0.05:   return "*"
    return "ns"





# =========================================
# SESSION METRICS
# =========================================

def engaged_vs_disengaged(file_path: Path) -> dict:
    df = pd.read_csv(file_path)

    # sanity check for needed columns
    needed = {"engagement_label","trialCorrect","RT","lickNumL","lickNumR"}
    missing = needed - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns in {file_path.name}: {sorted(missing)}")

    engaged = df[df["engagement_label"] == "engaged"].copy()
    disengaged = df[df["engagement_label"] == "disengaged"].copy()

    # Accuracy (%)
    engaged_avg = (engaged["trialCorrect"] == 1).mean() * 100 if len(engaged) else np.nan
    disengaged_avg = (disengaged["trialCorrect"] == 1).mean() * 100 if len(disengaged) else np.nan

    # L:R ratio (display only)
    eL, eR = engaged["lickNumL"].sum(), engaged["lickNumR"].sum()
    dL, dR = disengaged["lickNumL"].sum(), disengaged["lickNumR"].sum()
    engaged_ratio, engaged_side, engaged_ratio_str = dominant_ratio(eL, eR)
    disengaged_ratio, disengaged_side, disengaged_ratio_str = dominant_ratio(dL, dR)

    # Response time (ms), exclude trials with no licks & RT==0 for RT only
    engaged_rt_df = engaged[~((engaged["lickNumL"] == 0) & (engaged["lickNumR"] == 0) & (engaged["RT"] == 0))]
    disengaged_rt_df = disengaged[~((disengaged["lickNumL"] == 0) & (disengaged["lickNumR"] == 0) & (disengaged["RT"] == 0))]
    engaged_mean_rt = engaged_rt_df["RT"].mean()
    disengaged_mean_rt = disengaged_rt_df["RT"].mean()

    # Lick rate (per-trial then mean)
    lr_e_series = per_trial_lick_rates(engaged)
    lr_d_series = per_trial_lick_rates(disengaged)
    engaged_lr_avg = lr_e_series.mean() if len(lr_e_series) else np.nan
    disengaged_lr_avg = lr_d_series.mean() if len(lr_d_series) else np.nan

    # Stats (trial-level, Welch)
    # Accuracy
    acc_e = engaged["trialCorrect"].dropna()
    acc_d = disengaged["trialCorrect"].dropna()
    if len(acc_e) > 1 and len(acc_d) > 1:
        t_acc, p_acc = ttest_ind(acc_e, acc_d, equal_var=False)
    else:
        t_acc, p_acc = np.nan, np.nan

    # RT
    rt_e = engaged_rt_df["RT"].dropna()
    rt_d = disengaged_rt_df["RT"].dropna()
    if len(rt_e) > 1 and len(rt_d) > 1:
        t_rt, p_rt = ttest_ind(rt_e, rt_d, equal_var=False)
    else:
        t_rt, p_rt = np.nan, np.nan

    # Lick rate
    lr_e = lr_e_series.replace([np.inf, -np.inf], np.nan).dropna()
    lr_d = lr_d_series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(lr_e) > 1 and len(lr_d) > 1:
        t_lr, p_lr = ttest_ind(lr_e, lr_d, equal_var=False)
    else:
        t_lr, p_lr = np.nan, np.nan

    # Build one row (dict)
    session_id = file_path.parent.name  # folder name as session id
    row = {
        "session": session_id,
        "engaged_mean_performance": float(engaged_avg) if pd.notna(engaged_avg) else np.nan,
        "engaged_lick_ratio": engaged_ratio_str,
        "engaged_lick_rate": float(engaged_lr_avg) if pd.notna(engaged_lr_avg) else np.nan,
        "engaged_response_time": float(engaged_mean_rt) if pd.notna(engaged_mean_rt) else np.nan,
        "disengaged_mean_performance": float(disengaged_avg) if pd.notna(disengaged_avg) else np.nan,
        "disengaged_lick_ratio": disengaged_ratio_str,
        "disengaged_lick_rate": float(disengaged_lr_avg) if pd.notna(disengaged_lr_avg) else np.nan,
        "disengaged_response_time": float(disengaged_mean_rt) if pd.notna(disengaged_mean_rt) else np.nan,
        "t_acc": t_acc, "p_acc": p_acc,
        "t_rt":  t_rt,  "p_rt":  p_rt,
        "t_lr":  t_lr,  "p_lr":  p_lr,
        "n_trials": int(len(df)),
        "n_engaged": int(len(engaged)),
        "n_disengaged": int(len(disengaged))
    }
    return row




# =========================================
# PLOTTING HELPERS
# =========================================

def _plot_two_bar(session, title, e_val, d_val, ylabel, filename_suffix, p_value, outdir, accuracy_plot=False):
    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(2)
    vals = [e_val, d_val]
    safe_vals = [0 if (v is None or pd.isna(v)) else float(v) for v in vals]
    bars = ax.bar(x, safe_vals)

    ax.set_xticks(x, ["Engaged", "Disengaged"])
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} — {session}")

    # annotate bar values
    for rect, val in zip(bars, vals):
        val_txt = "NA" if pd.isna(val) else f"{float(val):.2f}"
        ax.text(rect.get_x() + rect.get_width()/2.0, rect.get_height(),
                val_txt, ha='center', va='bottom')

    # axis limits + chance line for accuracy only
    if accuracy_plot:
        ax.set_ylim(1, 100)
        ax.axhline(50, linestyle=":", linewidth=1)
    else:
        vmax = max(safe_vals) if len(safe_vals) else 1.0
        vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
        ax.set_ylim(0, vmax * 1.25)

    # --- fixed-distance significance bracket & stars ---
    ymin, ymax = ax.get_ylim()
    yr = ymax - ymin
    y_base = ymin + 0.90 * yr     # bracket base
    y_star = ymin + 0.95 * yr     # bracket top / star position

    stars = p_to_stars(p_value)
    ax.plot([x[0], x[0], x[1], x[1]], [y_base, y_star, y_star, y_base], color="black", linewidth=1)
    ax.text((x[0]+x[1])/2.0, y_star + 0.02*yr, stars, ha="center", va="bottom")

    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    out_name = f"{session}_{filename_suffix}.png"
    fig.savefig(os.path.join(outdir, out_name), dpi=150)
    plt.close(fig)
    print(f"Saved {out_name} -> {outdir}")



def _plot_ratio_text(session, engaged_ratio_str, disengaged_ratio_str, outdir):
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.axis('off')
    txt = (f"Engaged L:R = {engaged_ratio_str}\n"
           f"Disengaged L:R = {disengaged_ratio_str}")
    ax.text(0.5, 0.5, txt, ha='center', va='center')
    fig.tight_layout()
    out_name = f"{session}_lick_ratio.png"
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, out_name), dpi=150)
    plt.close(fig)
    print(f"Saved {out_name} -> {outdir}")



def make_plots_for_session(row: pd.Series, outdir: str):
    session = row["session"]


    _plot_two_bar(session, "Accuracy (%)",
                  row["engaged_mean_performance"],
                  row["disengaged_mean_performance"],
                  "Percent", "accuracy",
                  p_value=row["p_acc"], outdir=outdir, accuracy_plot=True)


    _plot_two_bar(session, "Response Time",
                  row["engaged_response_time"],
                  row["disengaged_response_time"],
                  "RT (ms)", "response_time",
                  p_value=row["p_rt"], outdir=outdir, accuracy_plot=False)


    _plot_two_bar(session, "Lick Rate",
                  row["engaged_lick_rate"],
                  row["disengaged_lick_rate"],
                  "licks/s", "lick_rate",
                  p_value=row["p_lr"], outdir=outdir, accuracy_plot=False)

    # Ratio text card
    _plot_ratio_text(session,
                     row["engaged_lick_ratio"],
                     row["disengaged_lick_ratio"],
                     outdir)




def plot_summary_points(metric_label, engaged_values, disengaged_values, p_value,
                        ylabel, outdir, filename_suffix, accuracy_plot=False):
    """Across-session summary: scatter points with mean ± significance stars."""
    fig, ax = plt.subplots(figsize=(6, 4))

    # Convert to Series and drop NaNs
    e = pd.Series(engaged_values, dtype=float).dropna()
    d = pd.Series(disengaged_values, dtype=float).dropna()

    # Scatter points for each group
    ax.scatter(np.full(len(e), 0), e, color="blue", alpha=0.7, label="Engaged")
    ax.scatter(np.full(len(d), 1), d, color="orange", alpha=0.7, label="Disengaged")

    # Means
    mean_e, mean_d = e.mean(), d.mean()
    ax.scatter(0, mean_e, color="black", marker="D", s=60, zorder=3)
    ax.scatter(1, mean_d, color="black", marker="D", s=60, zorder=3)

    # Axis setup
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Engaged", "Disengaged"])
    ax.set_ylabel(ylabel)
    ax.set_title(f"{metric_label} — Across Sessions")

    if accuracy_plot:
        ax.set_ylim(1, 100)
        ax.axhline(50, linestyle=":", linewidth=1)
    else:
        ydata = np.concatenate([e.values, d.values]) if (len(e) and len(d)) else np.array([0.0])
        ydata = ydata[np.isfinite(ydata)]
        if len(ydata) == 0:
            ydata = np.array([0.0])
        ymin = min(0.0, np.nanmin(ydata))
        ymax = np.nanmax(ydata)
        if not np.isfinite(ymax) or ymax <= ymin:
            ymax = ymin + 1.0
        ax.set_ylim(ymin, ymin + 1.25 * (ymax - ymin))

    # --- significance stars ---
    ymin, ymax = ax.get_ylim()
    yr = ymax - ymin
    y_star = ymin + 0.95 * yr
    y_base = ymin + 0.90 * yr

    # If stars are too close to ymax, push them up
    if (ymax - y_star) < (0.05 * yr):
        y_star = ymax - 0.05 * yr
        y_base = y_star - 0.05 * yr

    stars = p_to_stars(p_value)
    ax.plot([0, 0, 1, 1], [y_base, y_star, y_star, y_base],
            color="black", linewidth=1)
    ax.text(0.5, y_star + 0.02 * yr, stars, ha="center", va="bottom")

    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    out_name = f"AcrossSessions_{filename_suffix}.png"
    fig.savefig(os.path.join(outdir, out_name), dpi=150)
    plt.close(fig)
    print(f"Saved {out_name} -> {outdir}")


# =========================================
# MAIN LOOP
# =========================================

if not root_dir.exists():
    raise FileNotFoundError(f"root_dir does not exist: {root_dir}")

found_any = False
for file_path in root_dir.rglob(TARGET_FILENAME):
    sess_folder = str((file_path.parent / "glm_hmm_plots").resolve())



    found_any = True
    try:
        print(f"Found: {file_path}")
        row = engaged_vs_disengaged(file_path)
        # append to master DF
        data = pd.concat([data, pd.DataFrame([row])], ignore_index=True)
        # make per-session plots
        make_plots_for_session(pd.Series(row), sess_folder)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

if not found_any:
    print(f"No '{TARGET_FILENAME}' files found under {root_dir}")

# Show / Save summary
print("\nSUMMARY (first 10 rows)")
print(data.head(10).to_string(index=False))
# data.to_csv("session_summary.csv", index=False)




# =========================================
#  ACROSS-SESSION AVERAGES
# =========================================

# Keep only rows that have both engaged & disengaged for a given metric
def paired_dropna(df, e_col, d_col):
    sub = df[[e_col, d_col]].dropna()
    return sub[e_col].astype(float), sub[d_col].astype(float)

# 1) Means across sessions (Engaged vs Disengaged)
metrics = {
    "Accuracy (%)": ("engaged_mean_performance", "disengaged_mean_performance"),
    "Response Time (ms)": ("engaged_response_time", "disengaged_response_time"),
    "Lick Rate (licks/s)": ("engaged_lick_rate", "disengaged_lick_rate"),
}

summary_means = []
ttests = []

for label, (e_col, d_col) in metrics.items():
    e_vals, d_vals = paired_dropna(data, e_col, d_col)
    mean_e = float(e_vals.mean()) if len(e_vals) else np.nan
    mean_d = float(d_vals.mean()) if len(d_vals) else np.nan

    # 2) Paired t-test across sessions
    if len(e_vals) >= 2 and len(d_vals) >= 2:
        t_val, p_val = ttest_rel(e_vals, d_vals)
    else:
        t_val, p_val = np.nan, np.nan

    summary_means.append({"metric": label, "Engaged": mean_e, "Disengaged": mean_d})
    ttests.append({"metric": label, "t": t_val, "p": p_val, "n_pairs": len(e_vals)})

summary_means_df = pd.DataFrame(summary_means)
ttests_df = pd.DataFrame(ttests)

print("\n=== Across-session means ===")
print(summary_means_df.to_string(index=False))

print("\n=== Paired t-tests across sessions (Engaged vs Disengaged) ===")
print(ttests_df.to_string(index=False))


# 3) SUMMARY PLOT: grouped bars for Engaged vs Disengaged across metrics
# Build a quick lookup for paired p-values (across sessions)
pmap = {m: p for m, p in zip(ttests_df["metric"], ttests_df["p"])}

summary_outdir = os.path.join(str(root_dir.resolve()), "summary_plots")
os.makedirs(summary_outdir, exist_ok=True)

# Gather the raw paired data used for the paired t-tests
def paired_vals(df, e_col, d_col):
    sub = df[[e_col, d_col]].dropna()
    return sub[e_col].astype(float).values, sub[d_col].astype(float).values

# Accuracy
e_acc, d_acc = paired_vals(data, "engaged_mean_performance", "disengaged_mean_performance")
plot_summary_points(metric_label="Accuracy (%)",
                 engaged_values=e_acc, disengaged_values=d_acc,
                 p_value=pmap.get("Accuracy (%)", np.nan),
                 ylabel="Percent",
                 outdir=summary_outdir, filename_suffix="summary_accuracy",
                 accuracy_plot=True)

# Response Time
e_rt, d_rt = paired_vals(data, "engaged_response_time", "disengaged_response_time")
plot_summary_points(metric_label="Response Time (ms)",
                 engaged_values=e_rt, disengaged_values=d_rt,
                 p_value=pmap.get("Response Time (ms)", np.nan),
                 ylabel="RT (ms)",
                 outdir=summary_outdir, filename_suffix="summary_response_time",
                 accuracy_plot=False)

# Lick Rate
e_lr, d_lr = paired_vals(data, "engaged_lick_rate", "disengaged_lick_rate")
plot_summary_points(metric_label="Lick Rate (licks/s)",
                 engaged_values=e_lr, disengaged_values=d_lr,
                 p_value=pmap.get("Lick Rate (licks/s)", np.nan),
                 ylabel="licks/s",
                 outdir=summary_outdir, filename_suffix="summary_lick_rate",
                 accuracy_plot=False)