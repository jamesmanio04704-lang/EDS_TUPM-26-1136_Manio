import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import plotly.express as px


def generate_static_graphs(df: pd.DataFrame, static_dir: str = "outputs/static") -> list[str]:
    """Generates the 3 required static PNG graphs from the cleaned dataset."""
    os.makedirs(static_dir, exist_ok=True)
    generated_files = []

    # 1. Static Graph 1: Scatter Plot (Stator Current Magnitude vs. Winding Temperature)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    groups = [
        ("Nominal Load (<= 150 A)", "#1f77b4"),
        ("High-Load Risk (> 150 A)", "#d62728"),
    ]
    for label, color in groups:
        sub = df[df["load_group"] == label]
        ax.scatter(
            sub["stator_current_mag"],
            sub["stator_winding"],
            label=f"{label} (n={len(sub)})",
            color=color,
            alpha=0.55,
            s=18,
            edgecolors="none",
        )
    ax.axvline(150.0, color="#333333", linestyle="--", linewidth=1.2, label="150 A Load Threshold")
    ax.set_title("Stator Winding Temperature vs. Stator Current Magnitude (Profile 20)")
    ax.set_xlabel("Stator Current Magnitude Is (A)")
    ax.set_ylabel("Stator Winding Temperature (°C)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best")
    fig.tight_layout()
    p1 = os.path.join(static_dir, "static_1_scatter_current_temp.png")
    fig.savefig(p1)
    plt.close(fig)
    generated_files.append(p1)

    # 2. Static Graph 2: Boxplot (Temperature Distribution Across Operating Load Groups)
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    group_labels = ["Nominal Load (<= 150 A)", "High-Load Risk (> 150 A)"]
    box_data = [df[df["load_group"] == g]["stator_winding"].dropna().to_numpy() for g in group_labels]
    bp = ax.boxplot(
        box_data,
        tick_labels=group_labels,
        patch_artist=True,
        flierprops=dict(marker="o", markerfacecolor="#ff7f0e", markersize=5, alpha=0.7),
    )
    for patch, color in zip(bp["boxes"], ["#6baed6", "#fb6a4a"]):
        patch.set_facecolor(color)
    ax.set_title("Stator Winding Temperature Distribution & IQR Outliers by Load Group")
    ax.set_ylabel("Stator Winding Temperature (°C)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    p2 = os.path.join(static_dir, "static_2_boxplot_load_groups.png")
    fig.savefig(p2)
    plt.close(fig)
    generated_files.append(p2)

    # 3. Static Graph 3: Correlation Heatmap
    corr_cols = [
        "stator_winding", "stator_tooth", "coolant",
        "ambient", "stator_current_mag", "motor_speed", "torque"
    ]
    corr_labels = [
        "Winding (°C)", "Tooth (°C)", "Coolant (°C)",
        "Ambient (°C)", "Current Is (A)", "Speed (rpm)", "Torque (Nm)"
    ]
    corr_matrix = df[corr_cols].corr(method="pearson").to_numpy()

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    im = ax.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr_labels)))
    ax.set_yticks(np.arange(len(corr_labels)))
    ax.set_xticklabels(corr_labels, rotation=35, ha="right")
    ax.set_yticklabels(corr_labels)

    for i in range(len(corr_labels)):
        for j in range(len(corr_labels)):
            ax.text(j, i, f"{corr_matrix[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8.5)

    fig.colorbar(im, ax=ax, label="Pearson Correlation (r)")
    ax.set_title("Pearson Correlation Matrix of PMSM Thermal & Electrical Telemetry")
    fig.tight_layout()
    p3 = os.path.join(static_dir, "static_3_correlation_heatmap.png")
    fig.savefig(p3)
    plt.close(fig)
    generated_files.append(p3)

    return generated_files


def generate_animations(df: pd.DataFrame, anim_dir: str = "outputs/animations") -> list[str]:
    """Generates 2 distinct playable animations with Play/Pause controls."""
    os.makedirs(anim_dir, exist_ok=True)
    generated_anims = []

    # 1. Animation 1 (Plotly Interactive HTML): Chronological Thermal Progression
    # Downsample to 10-second intervals for smooth browser playback
    df_anim = df.iloc[::20].copy()
    df_anim["time_bin_min"] = (df_anim["elapsed_minutes"] // 2) * 2  # 2-minute frames

    fig_plotly = px.scatter(
        df_anim,
        x="stator_current_mag",
        y="stator_winding",
        animation_frame="time_bin_min",
        color="load_group",
        range_x=[0, max(250, df_anim["stator_current_mag"].max() * 1.05)],
        range_y=[df_anim["stator_winding"].min() - 5, df_anim["stator_winding"].max() + 5],
        labels={
            "stator_current_mag": "Stator Current Magnitude Is (A)",
            "stator_winding": "Stator Winding Temperature (°C)",
            "time_bin_min": "Elapsed Time Window (min)",
            "load_group": "Operating Regime",
        },
        title="Chronological Thermal Trajectory Across 2-Minute Operating Windows (Profile 20)",
    )
    fig_plotly.update_layout(template="plotly_white", height=520)
    a1 = os.path.join(anim_dir, "anim_1_plotly_thermal_progression.html")
    fig_plotly.write_html(a1, include_plotlyjs="cdn")
    generated_anims.append(a1)

    # 2. Animation 2 (Matplotlib Interactive JSHTML): Cumulative Thermal Profile Over Time
    df_sub = df.iloc[::25].reset_index(drop=True)
    n_frames = min(40, len(df_sub) // 3)
    step = max(1, len(df_sub) // n_frames)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
    line_winding, = ax.plot([], [], color="#d62728", linewidth=2, label="Stator Winding (°C)")
    line_tooth, = ax.plot([], [], color="#ff7f0e", linewidth=1.6, linestyle="--", label="Stator Tooth (°C)")
    line_coolant, = ax.plot([], [], color="#1f77b4", linewidth=1.4, label="Coolant (°C)")

    ax.set_xlim(df_sub["elapsed_minutes"].min(), df_sub["elapsed_minutes"].max())
    ax.set_ylim(df_sub["coolant"].min() - 3, df_sub["stator_winding"].max() + 5)
    ax.set_xlabel("Elapsed Session Time (minutes)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Cumulative Multi-Sensor Thermal Accumulation Over Time (Profile 20)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")

    def init():
        line_winding.set_data([], [])
        line_tooth.set_data([], [])
        line_coolant.set_data([], [])
        return line_winding, line_tooth, line_coolant

    def update(frame_idx):
        end_idx = min(len(df_sub), (frame_idx + 1) * step)
        x = df_sub["elapsed_minutes"].iloc[:end_idx]
        line_winding.set_data(x, df_sub["stator_winding"].iloc[:end_idx])
        line_tooth.set_data(x, df_sub["stator_tooth"].iloc[:end_idx])
        line_coolant.set_data(x, df_sub["coolant"].iloc[:end_idx])
        return line_winding, line_tooth, line_coolant

    ani = FuncAnimation(fig, update, frames=n_frames, init_func=init, interval=150, blit=True)
    a2 = os.path.join(anim_dir, "anim_2_matplotlib_thermal_curve.html")
    with open(a2, "w", encoding="utf-8") as f:
        f.write(ani.to_jshtml())
    plt.close(fig)
    generated_anims.append(a2)

    return generated_anims


def build_all_visualizations(cleaned_csv_path: str = "data/cleaned_motor_subset.csv") -> dict:
    df = pd.read_csv(cleaned_csv_path)
    static_files = generate_static_graphs(df)
    anim_files = generate_animations(df)
    return {"static_graphs": static_files, "animations": anim_files}


if __name__ == "__main__":
    print(build_all_visualizations())