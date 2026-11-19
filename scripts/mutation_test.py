"""Mutation testing: plant one bug at a time in the core logic and check that the tests notice.

For each mutant the file is edited in place, the suite runs without the golden tests (README and
committed-results checks, `-m "not golden"`), and the file is restored byte for byte. A mutant is
killed when the suite fails. Survivors are either fixed by adding a test or listed in EQUIVALENT
with the reason they cannot change any result. Writes results/mutation_report.json and
results/test_summary.json, then re-renders README.md.

    python scripts/mutation_test.py            # all mutants
    python scripts/mutation_test.py M03 M17    # selected mutants
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# id, file, original text (must occur exactly once), mutated text, what the bug means
MUTANTS = [
    ("M01", "src/envqa/dispersion.py", "return max(G * vs * ds**2 * (ts - ta) / (4 * ts), 0.0)",
     "return max(G * vs * ds**2 * (ts - ta) / (2 * ts), 0.0)", "buoyancy flux off by a factor of two"),
    ("M02", "src/envqa/dispersion.py", "return vs**2 * ds**2 * ta / (4 * ts)", "return vs**2 * ds**2 * ts / (4 * ta)",
     "momentum flux with the temperatures swapped"),
    ("M03", "src/envqa/dispersion.py", "return hs + 2 * ds * (vs / us - 1.5) if vs < 1.5 * us else hs",
     "return hs + 2 * ds * (vs / us - 1.0) if vs < 1.5 * us else hs", "stack-tip downwash constant"),
    ("M04", "src/envqa/dispersion.py", '"dh": 21.425 * fb ** 0.75 / us if fb < 55',
     '"dh": 21.425 * fb ** 0.70 / us if fb < 55', "neutral buoyant rise exponent"),
    ("M05", "src/envqa/dispersion.py", "38.71 * fb ** 0.6 / us}", "37.71 * fb ** 0.6 / us}",
     "large-flux rise coefficient"),
    ("M06", "src/envqa/dispersion.py", '"dh": 2.6 * (fb / (us * s)) ** (1 / 3)}',
     '"dh": 2.6 * (fb / (us * s)) ** 0.5}', "stable rise exponent"),
    ("M07", "src/envqa/dispersion.py", "DTHETA_DZ = {5: 0.020, 6: 0.035}", "DTHETA_DZ = {5: 0.035, 6: 0.020}",
     "potential temperature gradients of E and F swapped"),
    ("M08", "src/envqa/dispersion.py", "return 465.11628 * xk * np.tan(th)", "return 456.11628 * xk * np.tan(th)",
     "sigma-y constant mistyped"),
    ("M09", "src/envqa/dispersion.py", "m = (xk > lo) & (xk <= ub)", "m = (xk >= lo) & (xk < ub)",
     "sigma-z distance ranges closed on the wrong side"),
    ("M10", "src/envqa/dispersion.py", "return np.minimum(out, SZ_MAX)", "return out",
     "sigma-z not capped at 5000 m"),
    ("M11", "src/envqa/dispersion.py", "return SY_URBAN[stab] * x * (1 + 0.0004 * x) ** -0.5",
     "return SY_URBAN[stab] * x * (1 + 0.004 * x) ** -0.5", "urban sigma-y coefficient"),
    ("M12", "src/envqa/dispersion.py", "(np.asarray(dh, float) / 3.5) ** 2", "(np.asarray(dh, float) / 2.5) ** 2",
     "buoyancy-induced dispersion divisor"),
    ("M13", "src/envqa/dispersion.py", "v = np.where(sz / zi >= 1.6, np.sqrt(2 * np.pi) * sz / zi, v)",
     "v = np.where(sz / zi >= 1.0, np.sqrt(2 * np.pi) * sz / zi, v)", "well-mixed switch too early"),
    ("M14", "src/envqa/dispersion.py", "return np.where(he > zi, 0.0, v)", "return v",
     "plume above the lid still reaches the ground"),
    ("M15", "src/envqa/dispersion.py", "return q_gs * 1e6 / (2 * np.pi * us * sy * sz)",
     "return q_gs * 1e6 / (np.pi * us * sy * sz)", "missing factor 2 in the plume equation"),
    ("M16", "src/envqa/dispersion.py", "P_RURAL = {1: 0.07, 2: 0.07, 3: 0.10, 4: 0.15,",
     "P_RURAL = {1: 0.07, 2: 0.07, 3: 0.10, 4: 0.25,", "rural wind-profile exponent for D"),
    ("M17", "src/envqa/dispersion.py", "return max(float(u_ref) * (h / z_ref) ** p, 1.0)",
     "return max(float(u_ref) * (h / z_ref) ** p, 0.5)", "stack-height wind floor"),
    ("M18", "src/envqa/dispersion.py", "return max(320.0 * u10, he + 1.0)", "return max(300.0 * u10, he + 1.0)",
     "mechanical mixing height coefficient"),
    ("M19", "src/envqa/dispersion.py", "x = -dx_east * np.sin(a) - dy_north * np.cos(a)",
     "x = dx_east * np.sin(a) + dy_north * np.cos(a)", "plume blown towards the wind"),
    ("M20", "src/envqa/dispersion.py", "stab_eff = 5 if (urban and stab == 6) else stab", "stab_eff = stab",
     "urban option no longer merges F into E"),
    ("M21", "src/envqa/dispersion.py", "u10 = max(float(u10), 1.0)", "u10 = float(u10)",
     "light winds not raised to 1 m/s"),
    ("M22", "src/envqa/stability.py", "return int(np.floor(speed_ms / KNOT + 0.5))",
     "return int(np.floor(speed_ms / KNOT))", "knots truncated instead of rounded"),
    ("M23", "src/envqa/stability.py", "    if a > 60:\n        return 4", "    if a > 50:\n        return 4",
     "strong insolation limit"),
    ("M24", "src/envqa/stability.py", "return -2 if cover_tenths <= 4 else -1", "return -2 if cover_tenths <= 5 else -1",
     "night-time cloud threshold"),
    ("M25", "src/envqa/stability.py", "elif ceiling_ft < 16000:", "elif ceiling_ft < 10000:",
     "ceiling band limit"),
    ("M26", "src/envqa/stability.py", "return 6 if (merge_g and c == 7) else c", "return c",
     "class G not merged into F"),
    ("M27", "src/envqa/stability.py", "    [2, 2, 3, 4, 4, 4, 5],\n    [2, 3, 3, 4, 4, 4, 5],",
     "    [2, 2, 3, 4, 4, 4, 6],\n    [2, 3, 3, 4, 4, 4, 5],", "one cell of Turner's table"),
    ("M28", "src/envqa/solar.py", "return (0.006918 - 0.399912 * np.cos(g)", "return (0.006918 + 0.399912 * np.cos(g)",
     "declination with the wrong sign"),
    ("M29", "src/envqa/solar.py", "tst = minutes + eqt + 4 * lon", "tst = minutes + eqt - 4 * lon",
     "longitude correction with the wrong sign"),
    ("M30", "src/envqa/psi.py", '"pm25_twenty_four_hourly": (0, 12, 55, 150', '"pm25_twenty_four_hourly": (0, 12, 56, 150',
     "PM2.5 breakpoint mistyped"),
    ("M31", "src/envqa/psi.py", "return np.floor(np.asarray(v, dtype=float) + 0.5)", "return np.round(np.asarray(v, dtype=float))",
     "banker's rounding instead of half-up"),
    ("M32", "src/envqa/qaflags.py", "m = (d > max_step) & v.notna() & prev.notna()",
     "m = (d >= max_step) & v.notna() & prev.notna()", "rate limit inclusive"),
    ("M33", "src/envqa/qaflags.py", "        m = rl >= min_run\n        if min_value", "        m = rl > min_run\n        if min_value",
     "flat line needs one more repeat"),
    ("M34", "src/envqa/qaflags.py", "thr = np.maximum(abs_thr, rel_thr * ref)", "thr = np.minimum(abs_thr, rel_thr * ref)",
     "inter-region limit uses the smaller bound"),
    ("M35", "src/envqa/qaflags.py", "& (n >= min_others)", "& (n >= min_others - 1)",
     "inter-region check with too few regions"),
    ("M36", "src/envqa/qaflags.py", "nxt - prv == 2 * step", "nxt - prv <= 3 * step",
     "timestamp repaired when the slot is ambiguous"),
    ("M37", "src/envqa/qaflags.py", "if prv is None or pd.isna(prv) or ts[i] - prv != step:",
     "if prv is None or pd.isna(prv) or ts[i] - prv == step:", "the wrong copy of a duplicate is repaired"),
    ("M38", "src/envqa/qaflags.py", "return same.groupby(grp).cumsum() + v.notna().astype(int)",
     "return same.groupby(grp).cumsum() + 1", "missing values counted in runs"),
    ("M39", "src/envqa/evaluate.py", "f1 = 2 * precision * recall / (precision + recall)",
     "f1 = precision * recall / (precision + recall)", "F1 without the factor 2"),
    ("M40", "src/envqa/evaluate.py", 'w0, w1 = e["start"] - pre, e["end"] + post', 'w0, w1 = e["start"], e["end"] + post',
     "early alarms ignored"),
    ("M41", "src/envqa/evaluate.py", '"delay": (first - e["start"]) / unit', '"delay": (e["start"] - first) / unit',
     "delay with the wrong sign"),
    ("M42", "src/envqa/evaluate.py", "ends = np.where(edges == -1)[0] - 1", "ends = np.where(edges == -1)[0]",
     "runs end one step late"),
    ("M43", "src/envqa/detectors.py", "MAD_TO_SIGMA = 1.4826", "MAD_TO_SIGMA = 1.0", "MAD not scaled to sigma"),
    ("M44", "src/envqa/detectors.py", "return df.rolling(window, min_periods=min_periods).median().shift(1)",
     "return df.rolling(window, min_periods=min_periods).median()", "trailing median includes the current value"),
    ("M45", "src/envqa/detectors.py", "        sp = np.where(sp > h, 0.0, sp)\n", "",
     "CUSUM not reset after an alarm"),
    ("M46", "src/envqa/detectors.py", "rolling(extend + 1, min_periods=1)", "rolling(extend, min_periods=1)",
     "persistence one step short"),
    ("M47", "src/envqa/airqa.py", "lab = (diff.abs() >= threshold) & comparable", "lab = (diff.abs() > threshold) & comparable",
     "revision threshold exclusive"),
    ("M48", "src/envqa/airqa.py", "return (archive > level).sum(axis=1) >= min_regions",
     "return (archive > level).sum(axis=1) > min_regions", "band rule needs four regions"),
    ("M49", "src/envqa/airqa.py", "            s = max(0.0, s + v - k)\n        out[i] = s > h",
     "            s = s + v - k\n        out[i] = s > h", "episode CUSUM not floored at zero"),
    ("M50", "src/envqa/airqa.py", "return np.log1p(m) - np.log1p(base)", "return np.log1p(m) - np.log1p(base.shift(24))",
     "baseline window misaligned"),
    ("M51", "src/envqa/water.py", "shift = pd.Timedelta(minutes=1) - jump.iloc[i]", "shift = -jump.iloc[i]",
     "clock repair leaves a duplicate minute"),
    ("M52", "src/envqa/water.py", "RATE_MULTIPLE = 5.0", "RATE_MULTIPLE = 4.0", "water rate limit multiple"),
    ("M53", "src/envqa/isd.py", "COVER_TENTHS = {0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 7: 9, 8: 10, 9: 10}",
     "COVER_TENTHS = {0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 7: 8, 8: 10, 9: 10}", "BKN mapped to 8/10"),
    ("M54", "src/envqa/isd.py", "return float(max(codes))", "return float(min(codes))",
     "total cover from the lowest layer amount"),
    ("M55", "src/envqa/isd.py", "hs = [h for c, h in rec[\"layers\"] if 5 <= c <= 8 and not np.isnan(h)]",
     "hs = [h for c, h in rec[\"layers\"] if 4 <= c <= 8 and not np.isnan(h)]", "scattered layer counted as ceiling"),
    ("M56", "src/envqa/isd.py", 'd["wind_speed"] = (_int(ws, "9999") / 10.0)', 'd["wind_speed"] = (_int(ws, "9999") / 1.0)',
     "ISD wind speed scaling factor ignored"),
    ("M57", "src/envqa/met.py", "agg = agg.where(counts >= 0.75 * expected)", "agg = agg.where(counts >= 0.5 * expected)",
     "hourly completeness rule"),
    ("M58", "src/envqa/met.py", "        agg = agg * KNOT\n", "        agg = agg * 1.0\n", "wind speed left in knots"),
    ("M59", "src/envqa/inventory.py", "frac[i, j] = geom.intersection(shape).area / geom.area",
     "frac[i, j] = geom.intersection(shape).area", "land fraction not normalised"),
    ("M60", "src/envqa/airqa.py", "gap = np.maximum(0.0, np.maximum(lo - (c_pub + step / 2), (c_pub - step / 2) - hi))",
     "gap = np.maximum(0.0, np.maximum(lo - c_pub, c_pub - hi))", "concentration rounding ignored in the PSI check"),
    # added in review 2026-11-19: independent mutants the suite first missed, each now caught by a new test
    ("M61", "src/envqa/dispersion.py", "v = np.where(sz / zi >= 1.6, np.sqrt(2 * np.pi) * sz / zi, v)",
     "v = np.where(sz / zi >= 2.0, np.sqrt(2 * np.pi) * sz / zi, v)", "well-mixed switch at the wrong ratio"),
    ("M62", "src/envqa/psi.py", "out = np.where((x < 0) | (x > xb[-1]) | np.isnan(x), np.nan, out)",
     "out = np.where((x <= 0) | (x > xb[-1]) | np.isnan(x), np.nan, out)", "zero concentration treated as invalid"),
    ("M63", "src/envqa/evaluate.py", "hits = on[(on.index >= w0) & (on.index <= w1)]",
     "hits = on[(on.index > w0) & (on.index <= w1)]", "event window open at its start"),
    ("M64", "src/envqa/detectors.py", "m = zs.abs() > k", "m = zs.abs() >= k", "robust flag at exactly k"),
]

# mutants that cannot change any result, with the reason (filled in after analysis)
EQUIVALENT: dict[str, str] = {}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_tests(golden: bool = False, timeout: int = 900) -> tuple[int, str, float]:
    args = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    if not golden:
        args += ["-x", "-m", "not golden"]
    t0 = time.time()
    try:
        r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)[-2000:], time.time() - t0
    except subprocess.TimeoutExpired:
        return 99, "timeout", time.time() - t0


def count_tests() -> int:
    r = subprocess.run([PY, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                       capture_output=True, text=True)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    return int(m.group(1)) if m else sum(1 for line in r.stdout.splitlines() if "::" in line)


def main(selected):
    todo = [m for m in MUTANTS if not selected or m[0] in selected]
    originals = {f: (ROOT / f).read_bytes() for f in {m[1] for m in MUTANTS}}
    hashes = {f: sha(ROOT / f) for f in originals}
    code, out, dt = run_tests()
    if code != 0:
        raise SystemExit("the unmutated suite fails; fix it first:\n" + out)
    rows = []
    try:
        for mid, f, old, new, what in todo:
            p = ROOT / f
            text = originals[f].decode("utf-8")
            n = text.count(old)
            if n != 1:
                raise SystemExit(f"{mid}: original text found {n} times in {f}")
            p.write_bytes(text.replace(old, new).encode("utf-8"))
            try:
                code, out, dt = run_tests()
            finally:
                p.write_bytes(originals[f])
            killed = code != 0
            status = "killed" if killed else ("equivalent" if mid in EQUIVALENT else "survived")
            last = [line for line in out.splitlines() if line.startswith("FAILED") or "Error" in line][:1]
            rows.append({"id": mid, "file": f, "bug": what, "status": status, "seconds": round(dt, 1),
                         "caught_by": last[0][:160] if last else "", "reason": EQUIVALENT.get(mid, "")})
            print(f"{mid} {status:10s} {dt:5.1f}s  {what}", flush=True)
    finally:
        for f, b in originals.items():
            (ROOT / f).write_bytes(b)
    restored = all(sha(ROOT / f) == h for f, h in hashes.items())
    total = len(rows)
    killed = sum(r["status"] == "killed" for r in rows)
    equivalent = sum(r["status"] == "equivalent" for r in rows)
    survived = sum(r["status"] == "survived" for r in rows)
    report = {"total": total, "killed": killed, "equivalent": equivalent, "survived": survived,
              "score": killed / (total - equivalent) if total - equivalent else None,
              "excluded_tests": "golden (README and committed-results checks)", "restored_clean": restored,
              "mutants": rows}
    if not selected:
        (ROOT / "results" / "mutation_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8",
                                                               newline="\n")
        n = count_tests()
        (ROOT / "results" / "test_summary.json").write_text(json.dumps({"tests": n}, indent=1) + "\n",
                                                            encoding="utf-8", newline="\n")
        subprocess.run([PY, "scripts/render_readme.py"], cwd=ROOT, check=True)
    print(json.dumps({k: v for k, v in report.items() if k != "mutants"}, indent=1))
    if survived:
        raise SystemExit(f"{survived} mutant(s) survived")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
