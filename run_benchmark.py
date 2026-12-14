"""
Monte Carlo comparison of Least Squares (LSE) vs. Least Absolute Deviation (LAD)
on a 2D sinusoidal model across Gaussian and heavy-tailed noise regimes.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.estimators import fit_single_component, generate_2d_sinusoid

OUT_DIR = Path(__file__).resolve().parent


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/georgiab.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/georgia.ttf"]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def render_rmse_chart(df: pd.DataFrame, out_path: Path):
    """Draw a clean publication-style grouped bar chart comparing Amplitude RMSE."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 920, 480
    img = Image.new("RGB", (W, H), "#ffffff")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_axis = _load_font(13, bold=True)
    f_tick = _load_font(12, bold=False)

    draw.text(
        (55, 24),
        "2D Sinusoidal Amplitude Estimation Error: LSE vs. LAD",
        fill="#111827",
        font=f_title,
    )
    draw.text(
        (55, 52),
        "Monte Carlo RMSE on 20x20 grid (lower is better; n_trials = 30 per noise regime)",
        fill="#4b5563",
        font=f_sub,
    )

    left, top, right, bottom = 85, 105, 865, 395
    draw.line([(left, bottom), (right, bottom)], fill="#374151", width=2)
    draw.line([(left, top), (left, bottom)], fill="#374151", width=2)

    regimes = df["noise_regime"].tolist()
    lse_vals = df["lse_amp_rmse"].tolist()
    lad_vals = df["lad_amp_rmse"].tolist()
    max_val = max(max(lse_vals), max(lad_vals)) * 1.18

    # Y-axis grid
    for k in range(5):
        yv = max_val * k / 4.0
        yp = int(bottom - (yv / max_val) * (bottom - top))
        draw.line([(left, yp), (right, yp)], fill="#e5e7eb", width=1)
        draw.text((25, yp - 7), f"{yv:.2f}", fill="#4b5563", font=f_tick)

    group_w = (right - left) / len(regimes)
    bar_w = 58
    for idx, (reg, lse_v, lad_v) in enumerate(zip(regimes, lse_vals, lad_vals)):
        cx = left + (idx + 0.5) * group_w
        # LSE bar
        h_lse = int((lse_v / max_val) * (bottom - top))
        x1_lse, x2_lse = int(cx - bar_w - 6), int(cx - 6)
        draw.rectangle([x1_lse, bottom - h_lse, x2_lse, bottom], fill="#94a3b8")
        draw.text((x1_lse + 8, bottom - h_lse - 18), f"{lse_v:.2f}", fill="#334155", font=f_tick)

        # LAD bar
        h_lad = int((lad_v / max_val) * (bottom - top))
        x1_lad, x2_lad = int(cx + 6), int(cx + bar_w + 6)
        draw.rectangle([x1_lad, bottom - h_lad, x2_lad, bottom], fill="#0f766e")
        draw.text((x1_lad + 8, bottom - h_lad - 18), f"{lad_v:.2f}", fill="#0f766e", font=f_tick)

        draw.text((int(cx - len(reg) * 3.3), bottom + 14), reg, fill="#111827", font=f_axis)

    # Legend
    draw.rectangle([620, 92, 636, 108], fill="#94a3b8")
    draw.text((644, 92), "Least Squares (LSE)", fill="#334155", font=f_tick)
    draw.rectangle([620, 116, 636, 132], fill="#0f766e")
    draw.text((644, 116), "Least Absolute Deviation (LAD)", fill="#0f766e", font=f_tick)

    img.save(out_path)


def main():
    rng = np.random.default_rng(42)
    M, N = 20, 20
    true_A, true_B = 2.5, 1.8
    true_lam, true_mu = 0.78, 1.24
    n_trials = 30

    regimes = {
        "Gaussian N(0,1)": lambda: rng.standard_normal((M, N)),
        "Student-t (df=2)": lambda: rng.standard_t(df=2, size=(M, N)),
        "10% Cauchy Mix": lambda: np.where(
            rng.random((M, N)) < 0.10,
            rng.standard_cauchy((M, N)) * 2.0,
            rng.standard_normal((M, N)) * 0.5,
        ),
    }

    rows = []
    for name, sampler in regimes.items():
        lse_amp_sq, lad_amp_sq = [], []
        lse_freq_sq, lad_freq_sq = [], []
        for _ in range(n_trials):
            y = generate_2d_sinusoid(
                M, N, [(true_A, true_B)], [(true_lam, true_mu)], noise=sampler()
            )
            e_lse = fit_single_component(y, method="lse")
            e_lad = fit_single_component(y, method="lad")

            lse_amp_sq.append((e_lse["A"] - true_A) ** 2 + (e_lse["B"] - true_B) ** 2)
            lad_amp_sq.append((e_lad["A"] - true_A) ** 2 + (e_lad["B"] - true_B) ** 2)
            lse_freq_sq.append((e_lse["lambda"] - true_lam) ** 2 + (e_lse["mu"] - true_mu) ** 2)
            lad_freq_sq.append((e_lad["lambda"] - true_lam) ** 2 + (e_lad["mu"] - true_mu) ** 2)

        rows.append(
            {
                "noise_regime": name,
                "lse_amp_rmse": round(float(np.sqrt(np.mean(lse_amp_sq))), 4),
                "lad_amp_rmse": round(float(np.sqrt(np.mean(lad_amp_sq))), 4),
                "lse_freq_rmse": round(float(np.sqrt(np.mean(lse_freq_sq))), 4),
                "lad_freq_rmse": round(float(np.sqrt(np.mean(lad_freq_sq))), 4),
            }
        )

    df = pd.DataFrame(rows)
    res_dir = OUT_DIR / "results"
    res_dir.mkdir(exist_ok=True)
    df.to_csv(res_dir / "benchmark_summary.csv", index=False)
    render_rmse_chart(df, OUT_DIR / "assets" / "lse_vs_lad_rmse.png")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
