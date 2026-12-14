# Robust LAD Estimation for 2-Dimensional Sinusoidal Models

Companion Python/NumPy Monte Carlo benchmark illustrating the robustness of **Least Absolute Deviation (`LAD`, $L_1$)** and **Regression Quantile (`RQE`, check-loss)** estimation compared to **Least Squares (`LSE`, $L_2$)** for 2-dimensional sinusoidal signal models under heavy-tailed non-Gaussian noise:

$$y(m, n) = \sum_{k=1}^{p} \Big( A_k \cos(\lambda_k m + \mu_k n) + B_k \sin(\lambda_k m + \mu_k n) \Big) + e(m, n), \quad 1 \le m \le M,\; 1 \le n \le N$$

> **Paper Reference:**  
> S. Roy, A. Mitra, & **N. K. Archak** (2023). *On Consistency and Asymptotic Normality of Least Absolute Deviation Estimators for 2-Dimensional Sinusoidal Model*. [`arXiv:2301.03229 [math.ST]`](https://arxiv.org/abs/2301.03229).  
> *(Related manuscript in preparation: Roy, Archak, & Mitra, 2026 — Regression Quantile Estimation for 2D Sinusoidal Models.)*

---

## Monte Carlo Benchmark Results (`20 x 20` Grid, 30 Trials)

| Noise Regime | LSE Amplitude RMSE | LAD Amplitude RMSE | LSE Frequency RMSE | LAD Frequency RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Gaussian $\mathcal{N}(0, 1)$** | **0.2095** | 0.2685 | **0.0062** | 0.0073 |
| **Student-*t* ($\text{df}=2$, heavy-tailed)** | 0.6568 | **0.2355** | 0.0195 | **0.0080** |
| **10% Cauchy Contamination** | 2.3186 | **0.1340** | 0.0554 | **0.0039** |

Under pure Gaussian errors, `LSE` achieves slightly tighter asymptotic efficiency, whereas under heavy-tailed Student-*t* and Cauchy-contaminated regimes `LAD` maintains stable recovery (`~17x` lower amplitude RMSE under 10% Cauchy contamination).

![LSE vs LAD Amplitude RMSE](assets/lse_vs_lad_rmse.png)

---

## Repository Structure
- `src/estimators.py` — Data generator, MAD-winsorized coarse 2D periodogram initialization, IRLS check-loss linear solver, and multi-scale frequency refinement for `lse`, `lad`, and `rqe`.
- `run_benchmark.py` — Runs the Monte Carlo comparison, exports `results/benchmark_summary.csv`, and generates `assets/lse_vs_lad_rmse.png`.
- `tests/test_estimators.py` — Unit tests verifying noiseless exact recovery and `LAD` robustness against extreme heavy-tailed impulse outliers.

## Quickstart
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_benchmark.py
```
