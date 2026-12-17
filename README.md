# Identifying a damped eigenvalue from critical decay at one site in a population ring

Code and numerical results for the article and its supplementary material. The tables report solutions of the specified population equations, spectral calculations and estimates computed from those solutions. The programs integrate the differential equations with SciPy's DOP853 solver. The measurement-noise tests add Gaussian draws to the computed trajectories after integration. The corresponding scripts specify the random seeds, sampling times and noise levels.

## Run the calculations

Use a fresh working copy of the extracted folder. These commands were tested with Python 3.12.2, NumPy 1.26.4, SciPy 1.13.1 and Matplotlib 3.9.2.

~~~sh
python3 -m pip install -r requirements.txt
python3 reproduce.py --check-only
python3 reproduce.py
~~~

The check-only command reads the supplied CSV files and verifies counts, quantiles, inversion, calibration, error calculations and solver comparisons. The full command runs 21 numerical and plotting programs, writes CSV and PDF files in this directory, prints additional checks and then verifies the results. Scripts import local modules, so keep all Python files together. The full run can start from just the Python files in an environment with the dependencies. OpenBLAS and OpenMP use one thread each. Results close to roundoff and the final reported digits can depend on the numerical libraries.

## From computational outputs to the paper

The driver runs the following programs in order. All plots use figure_style.py. The paper and supplement are distributed separately. To refresh the typeset figures, copy the corresponding regenerated PDF files to the directory of the relevant TeX file.

| Program | Paper location | Output or printed diagnostic |
| --- | --- | --- |
| shooting.py | Sec. VI, Table S4 | shooting.csv contains periods, amplitudes, closure, peak order and Floquet measurements |
| waves.py | Fig. 4 | waves.pdf shows onset damping and two full-period shooting solutions |
| pole_recovery.py | Sec. S1.3 | pole_recovery.csv contains three full-state logarithmic fits per spectrum |
| response_check.py | Fig. S1 | response_check.pdf compares the full-state fits with the two spectra |
| quotient.py | Sec. S4, Fig. S4 | quotient.csv and quotient.pdf compare exact repetitions and a transverse perturbation |
| selection_check.py | Sec. S5, Fig. S5 | selection_check.pdf and endpoint checks use initial_state for five starts in each model |
| angular_prediction.py | Sec. S2, Table S5 | angular_prediction.csv compares analytic contributions to the fourth-order response with 64- and 128-phase integrations |
| order_checks.py | Sec. S3 | check_order_three defines the nonrepeated nine-site profiles. The script also tests instantaneous cancellation at order four |
| replicator_check.py | Sec. S1.4 | Full-state phase drift and inverse-power slopes in the strategy game |
| single_site.py | Sec. IV, Table S1 | single_site.csv contains 318 window and method summaries. peak_pilot.csv holds 27 pilot-frequency tests |
| single_site_figure.py | Fig. 2 | single_site.pdf uses the full clean set and the two five-site timing and noise tests |
| wave_prediction.py | Sec. VI, Table II | wave_prediction.csv compares the linear, measured-ratio and exact-ratio predictions with shooting.csv |
| inferred_angular.py | Sec. V, Sec. S2.1 | inferred_angular.csv compares seven new sweeps with three predictions each |
| ring_comparison.py | Figs. 3 and S3, Table S6 | prediction.pdf uses the 64-angle amplitude scan and inferred_angular.csv. ring_comparison.pdf shows modal energy, relaxation and the three-class orbit. The two-gain RMS comparison is printed |
| site_diagnostics.py | Fig. 1, Tables S2–S3 | site0_curves.csv records 1600 plotted cycles. conditioning.csv gives each system's sensitivity and errors. paired_noise.csv contains the paired noise experiment |
| opening_figure.py | Fig. 1 | site0.pdf uses only the two scalar traces. The fits use all cycles, including those omitted from the markers |
| robustness.py | Sec. S1.6 | robustness.csv tests residual growth, fixed-spectrum changes to eigenvectors and fixed-step sampling |
| robustness_figure.py | Fig. S2 | robustness.pdf uses robustness.csv and single_site.csv for sensitivity and observation-window comparisons |
| leakage.py | Secs. S1.7 and S7, Table S7 | leakage.csv contains 1592 clean comparisons and solver checks. leakage_noise.csv contains 102 summaries of paired noise trials |
| leakage_figure.py | Fig. S6 | leakage_test.pdf compares the eight additional spectra with exact timing, with and without noise |
| critical_gains.py | Sec. VI B, Corollary 7 | critical_gains.csv recovers direction, two gains and the intrinsic growth rate in 10 one-site records from the last two rows of Table S1 |

## Interpretation

- The physical linearization is A. In single_site.py the prescribed eigenvalues are those of A. For a population system with unit equilibrium, the interaction matrix is C = −A. The positive temporal frequency fixes the signed index j. The period of the spatial pattern is d = N / gcd(N,j). The clock for folded strategies is described in Sec. S4.
- Table S1 rows 1 through 9 correspond to LV4, LV5a, LV5b, LV5z, LV6, LV10, Rep5, gain0.3 and gain1. Records from sites on one trajectory are dependent. For the clean test, each maximum is across sites. Fields with first refer to site 0 or, in tests with noise, the first realization. The relative errors in CSV files are fractions. Multiply by 100 for percentages.
- With L = 12 samples, cycle windows include n through 2n − 1. Each cycle is divided by its own mean. The methods drift, joint and shape respectively denote a fixed-frequency phase fit, a joint frequency and phase fit, and the second temporal harmonic estimate. A separate frequency pilot detects site-zero peaks at time steps of 0.25.
- Figure 1 uses site 0 of rows 2 and 3 only. Its two slopes are obtained by regressing inverse_change on cycle and phase_change on S with intercepts. Figure S1 instead uses a spatial projection and a logarithmic regressor. Its three windows start at cycles 400, 800 and 1200 and end before cycles 800, 1600 and 1600 respectively.
- In single_site.csv, measurement_sd is the standard deviation relative to equilibrium, frequency_bias is the fractional reference-frequency error and bias_with_sd_0.001 includes both. All noise is added before normalization. There are 400 realizations per noisy condition. Seeds 20261213 and 20261214 are used for the two Fig. 1 systems. The separate paired experiment uses seed 91707, a single array of shape (400, 800, 12) reused across biases and methods on row 8. The reported quantiles describe the empirical distribution.
- Figure 3(a) sweeps 64 input angles at each absolute amplitude with unit equilibrium. The two-gain ring there has r = c. Figure 3(b) uses a separate sweep of 128 input angles, relative amplitude 0.01 and r = 1 for both two-gain rings. The prediction uses the frequency and damped eigenvalue with supplied spatial period and ordering. Verification uses the full field. The angular index refers to input phase at fixed time T = 2.
- In shooting.csv and wave_prediction.csv the column h is the gain offset. The period uses the onset ratio and the continued linear pair, without requiring inversion of p. The absolute amplitude also requires the onset equilibrium. Table II divides errors by measured values. Table S4 divides the measured amplitude by the analytic leading amplitude.
- In robustness.csv the 840 rows cover two spectra, five sites, six windows and 14 protocols per spectrum. Three refined protocols repeat the two largest signed changes in growth and the largest mixing perturbation. The epsilon field denotes the mixing parameter. For fixed-step data the design at spacing 0.5 comprises a constant plus two sine and cosine pairs.
- In Sec. S7 both waveform methods use n − 1 responses on cycles n through 2n − 2. The correction needs the fundamental on the last cycle. Figure 2 uses all n uncorrected responses. The phase method always uses all n cycles. The improved waveform bound requires exact timing and L at least 6. L = 5 deliberately tests aliasing.
- In leakage.csv, kind selects the original or additional spectra. Refined rows (refined = 1) repeat the last L = 12 window at tighter tolerances. In leakage_noise.csv each system uses the same 400 site-zero Gaussian arrays for all methods and both noise levels. Seeds start at 20261215 for A through H and continue with Table S1 in row order. The column above_ten_percent counts individual relative errors exceeding 0.1.
- In critical_gains.csv each row uses one of the 10 site records at n = 800, L = 12, from two noiseless trajectories. The inversion takes the calibrated physical frequency and the imaginary part of the phase-drift estimate from leakage.csv. The pole's real part supplies the residual check. The true parameters are used only for verification. The signs of the edge directions and unit self-limitation are part of the model specification. This reconstruction uses existing data, separate from the initial-phase prediction in Fig. 3.
