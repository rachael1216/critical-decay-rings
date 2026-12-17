"""Regenerate every numerical example or check the archived numeric summaries."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROGRAMS = ("shooting", "waves", "pole_recovery", "response_check",
            "quotient", "selection_check", "angular_prediction",
            "order_checks", "replicator_check", "single_site", "single_site_figure",
            "wave_prediction", "inferred_angular", "ring_comparison",
            "site_diagnostics", "opening_figure", "robustness", "robustness_figure",
            "leakage", "leakage_figure", "critical_gains")


def read_table(name):
    with (ROOT / (name+".csv")).open(newline="") as source:
        return list(csv.DictReader(source))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_leakage():
    records = read_table("leakage")
    require(len(records) == 1592, "Incomplete leakage comparison")
    seen = set()
    refined, standard = {}, {}
    for row in records:
        key = tuple(row[k] for k in ("case","site","first_cycle","L","refined"))
        require(key not in seen, "Duplicate leakage row")
        seen.add(key)
        require(int(row["response_cycles"]) == int(row["first_cycle"])-1,
                "Unequal response windows")
        p = complex(float(row["target_re"]),float(row["target_im"]))
        for field in ("raw","drift","corrected"):
            est = complex(float(row[field+"_re"]),float(row[field+"_im"]))
            require(math.isclose(abs(est/p-1),float(row[field+"_error"]),abs_tol=1e-12),
                    "Leakage error value changed")
        if key[2:4] == ("800","12") and row["kind"]=="new":
            values = refined if key[-1]=="1" else standard
            values[key[:2]] = est/p
    require(len(standard)==68 and standard.keys()==refined.keys(), "Missing refinement")
    delta = max(abs(standard[k]-refined[k]) for k in standard)
    require(delta < 1e-7, "Refine the additional integrations")
    print("Leakage refinement, maximum relative change:", f"{delta:.4g}")
    for kind,expected in (("new",68),("original",50)):
        for n in (25,50,100,200,400,800):
            block=[r for r in records if r["kind"]==kind and r["L"]=="12"
                   and r["refined"]=="0" and int(r["first_cycle"])==n]
            require(len(block)==expected, "Incomplete twelve-sample comparison")
            if n==800:
                print(kind,"raw, corrected (799 response cycles) and drift (800 cycles):",
                      *[f"{max(float(r[k+'_error']) for r in block):.6%}"
                        for k in ("raw","corrected","drift")])
    noise=read_table("leakage_noise")
    require(len(noise)==102, "Incomplete noise comparison")
    for row in noise:
        lo,med,hi = (float(row[k]) for k in ("q10","median","q90"))
        require(int(row["trials"])==400 and 0 <= lo <= med <= hi and math.isfinite(hi),
                "Invalid noise quantiles")
    for sigma in (1e-4,1e-3):
        nm = {(r["case"],r["method"]):float(r["median"]) for r in noise
              if float(r["noise_sd"])==sigma}
        require(len(nm)==51, "Missing paired noise cases")
        cases = "ABCDEFGH"
        print("New systems at sigma", sigma, "with lower median after correction:",
                  sum(nm[c,"corrected"]<nm[c,"raw"] for c in cases), "of",len(cases))


def verify_gains():
    from critical_gains import evaluate
    rows = read_table("critical_gains")
    recalc = list(evaluate())
    expected = {(name,k) for name in ("gain0.3","gain1") for k in range(5)}
    require(len(rows)==len(recalc)==10 and
            {(r["case"],int(r["site"])) for r in rows}==expected, "Missing gain rows")
    for row,value in zip(rows,recalc):
        require(row["case"]==value["case"] and
                all(math.isclose(float(row[k]),v,rel_tol=1e-10,abs_tol=1e-12)
                    for k,v in value.items() if k!="case"), "Incorrect gain recovery")
        require(row["estimated_j"]==row["true_j"], "Direction mismatch")
        require(all(float(row[k])>0 for k in ("estimated_g","estimated_c","estimated_r")),
                "Nonphysical fitted parameter")
    print("Oriented five-site model, 10 records. Maximum relative errors in percent")
    for field in ("error_g","error_c","error_r"):
        print(field, 100*max(float(row[field]) for row in rows))


def verify():
    verify_leakage()
    verify_gains()
    records = read_table("single_site")
    require(len(records) == 318, "Some site windows are missing")
    for r in records:
        q = [float(r["relative_"+name]) for name in ("q10", "median", "q90", "max")]
        require(all(math.isfinite(x) and x >= 0 for x in q) and sorted(q) == q,
                "Invalid error quantiles")
        require(int(r["end_exclusive"]) == 2*int(r["first_cycle"]), "Window mismatch")
        if r["test"] in ("measurement_sd", "bias_with_sd_0.001"):
            require(int(r["count"]) == 400, "Unexpected number of realizations")
    late = [r for r in records if r["first_cycle"] == "800"]
    clean = [r for r in late if r["test"] == "clean_sites" and r["method"] == "drift"]
    require(len(clean) == 9 and sum(int(r["count"]) for r in clean) == 50,
            "Expected nine trajectories giving 50 site records")
    diag = read_table("conditioning")
    require(len(diag)==9 and len(read_table("site0_curves"))==1600, "Site-0 data missing")
    for row in diag:
        estimate = complex(float(row["site0_re"]),float(row["site0_im"]))
        truth = complex(float(row["p_re"]),float(row["p_im"]))
        omega = float(row["omega"])
        D = float(row["beta"])-1j*(float(row["chi"])+omega)
        require(abs(2j*omega-omega**2/D-estimate)<1e-9, "Site 0 inverse failed")
        require(math.isclose(abs(2j*omega-truth)**2/(omega*abs(truth)),
                             float(row["amplification"])), "Conditioning mismatch")
    for method in ("drift","joint","shape"):
        for start in (25,50,100,200,400,800):
            group = [r for r in records if r["test"]=="clean_sites"
                     and r["method"]==method and int(r["first_cycle"])==start]
            require(len(group)==9 and max(group,key=lambda x:float(x["relative_max"]))["case"]=="gain0.3",
                    "The maximum error case changed")
    stress = read_table("paired_noise")
    require(len(stress)==9 and all(int(r["count"])==400 and
            0 <= float(r["q10"]) <= float(r["median"]) <= float(r["q90"])
            for r in stress), "Paired noise quantiles missing")
    print("All 18 maxima, site 0 estimates, and paired noise summaries checked.")
    pilots = read_table("peak_pilot")
    require(len(pilots) == 27, "Missing pilot experiments")
    finals = [r for r in pilots if r["first_cycle"] == "800"]
    print("Maximum calibrated relative pole error, 50 sites:",
          f"{max(float(r['relative_max']) for r in clean):.5%}")
    print("Maximum peak-based relative pole error, nine sites:",
          f"{max(float(r['relative_pole_error']) for r in finals):.5%}")
    for method in ("drift", "joint", "shape"):
        biased = [r for r in late if r["test"] == "frequency_bias" and r["method"] == method]
        require(len(biased) == 4, "Missing frequency biases")
        print("Maximum biased-reference error", method,
              f"{max(float(r['relative_max']) for r in biased):.5%}")
    angular = read_table("inferred_angular")
    for method in ("calibrated", "from_peaks", "true_spectrum"):
        group = [r for r in angular if r["method"] == method]
        require(len(group) == 7, "Missing angular sweeps")
        for r in group:
            observed = complex(float(r["observed_re"]), float(r["observed_im"]))
            predicted = complex(float(r["predicted_re"]), float(r["predicted_im"]))
            require(math.isclose(abs(predicted/observed-1), float(r["relative_complex_error"]),
                                 abs_tol=1e-12), "Angular error mismatch")
        print("Maximum relative angular error", method,
              f"{max(float(r['relative_complex_error']) for r in group):.5%}")
    waves = read_table("wave_prediction")
    orbits = {(r["g"],r["h"]):r for r in read_table("shooting")}
    require(len(waves) == len(orbits) == 4, "Missing rotating-wave tests")
    for r in waves:
        measured = float(orbits[r["g"],r["h"]]["period"])
        for value, error in [("predicted_period","corrected_period_error"),
                             ("linear_period","linear_period_error"),
                             ("analytic_period","analytic_period_error")]:
            require(math.isclose(abs(float(r[value])/measured-1), float(r[error]),
                                 abs_tol=1e-12), "Period error mismatch")
        require(float(r["corrected_period_error"]) < float(r["linear_period_error"]),
                "One of the four period comparisons did not reproduce")
    departures = read_table("robustness")
    require(len(departures) == 840, "Missing sensitivity tests")
    primary, refined = {}, {}
    for row in departures:
        estimate = complex(float(row["estimate_re"]), float(row["estimate_im"]))
        target = complex(float(row["target_re"]), float(row["target_im"]))
        require(math.isclose(abs(estimate/target-1), float(row["relative_error"]),
                             abs_tol=1e-12), "Sensitivity error mismatch")
        require(float(row["spectrum_error"]) < 1e-12, "Linear spectrum changed")
        if row["test"] == "fixed_step":
            require(float(row["design_condition"]) < 1.56, "Harmonic design changed")
        key = tuple(row[k] for k in ("case", "test", "site", "first_cycle", "mu", "epsilon"))
        group = refined if row["refinement"] == "1" else primary
        require(key not in group, "Duplicate sensitivity row")
        group[key] = estimate/target
    require(len(refined) == 180 and refined.keys() <= primary.keys(), "Unpaired refinement")
    delta = max(abs(primary[k]-z) for k, z in refined.items())
    print("Largest change on refinement, relative to pole magnitude:", f"{delta:.4g}")
    require(delta < 1e-7, "Check sensitivity-test solver tolerances")
    for test in ("critical", "growth", "mix", "fixed_step"):
        subset = [r for r in departures if r["test"] == test
                  and r["refinement"] == "0" and r["first_cycle"] == "800"]
        key = "epsilon" if test == "mix" else "mu"
        for level in sorted({abs(float(r[key])) for r in subset}):
            maximum = max(float(r["relative_error"]) for r in subset
                          if abs(float(r[key])) == level)
            print(test, level, "late maximum error:", f"{maximum:.5%}")
    for name in ("LV5a", "LV5b"):
        for method in ("drift", "shape"):
            group = [r for r in records if r["case"] == name and r["method"] == method
                     and r["test"] == "measurement_sd" and r["level"] == "0.001"]
            best = min(group, key=lambda r:float(r["relative_median"]))
            print(name, method, "lowest tested median error, n =", best["first_cycle"])
    # Reconstruct the fitted response from its archived pole and frequency.
    for row in records:
        if (row["test"] == "frequency_bias" and row["method"] == "joint"
                and row["case"] == "LV5b" and float(row["level"]) == 1e-5
                and row["first_cycle"] in ("400", "800")):
            w = float(row["joint_omega_first"])
            p = complex(float(row["first_re"]), float(row["first_im"]))
            coefficient = w**2/(2j*w-p)
            print("Joint-fit absolute beta, chi errors at n =", row["first_cycle"],
                  abs(coefficient.real-.5), abs(-coefficient.imag-w+1.5))
    print("All numerical table checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                        help="Check the archived CSV files without repeating the numerical calculations")
    args = parser.parse_args()
    if not args.check_only:
        environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        for program in PROGRAMS:
            print(f"Running {program}.py", flush=True)
            subprocess.run([sys.executable, program+".py"], check=True,
                           cwd=ROOT, env=environment)
    verify()
