"""Check public tables and reproduce the primary comparisons with standard Python."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results" / "autosomes"


def rows(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    audit = json.loads((ROOT / "audit.json").read_text())
    sizes = [audit[k]["rows"] for k in ("train", "validation", "test")]
    check(sizes == [120000, 20000, 60000], "Unexpected partition sizes")
    cfg = json.loads((ROOT / "validation.json").read_text())
    runs = rows("metrics.csv")
    metrics = {r["name"]: r for r in runs}
    probes = [f"r{radius}_l{layer}" for radius in (100, 4, 8, 16, 32) for layer in range(17)]
    bases = [f"oh{radius}" for radius in (0, 4, 8, 16, 32, 100)]
    check(len(runs) == 93 and set(metrics) == set(probes + bases + ["gc", "outer"]), "Incomplete grid")
    for name, row in metrics.items():
        scores = cfg["fits"][name]["scores"]
        check(len(scores) == 6 and max(scores) == float(row["validation"]), name)
        check(cfg["C"][scores.index(max(scores))] == float(row["C"]), name)
        for key in ("accuracy", "auroc", "average_precision"):
            check(0 <= float(row[key]) <= 1, f"Bad {key} for {name}")

    # Select from validation scores only. Test metrics enter after selection.
    winners = [max(group, key=lambda k: float(metrics[k]["validation"])) for group in (probes, bases)]
    check(winners == cfg["winners"], "Validation choices differ")
    print("Rows (training, validation, test)", sizes)
    for k in winners:
        print(f"{k} test AUROC {float(metrics[k]['auroc']):.6f}")

    # Selection coincided with one planned comparison, so two rows repeat.
    pairs = set()
    for r in rows("intervals.csv"):
        if r["metric"] != "auroc" or not r["minus"]:
            continue
        a, b = r["name"], r["minus"]
        diff = float(metrics[a]["auroc"]) - float(metrics[b]["auroc"])
        check(math.isclose(diff, float(r["value"]), abs_tol=1e-12), "AUROC difference")
        if (a, b) not in pairs:
            print(f"{a} minus {b} = {diff:+.6f}, archived 95% CI "
                  f"[{float(r['low']):.6f}, {float(r['high']):.6f}]")
        pairs.add((a, b))
    check(pairs == {tuple(winners), ("r100_l1","oh100"), ("r100_l1","oh4")}, "Missing contrast")
    expected = {(k, n, s) for k in ("oh4", "oh100", "r100_l1")
                for n in (800,2000,4000,8000,16000,32000,64000) for s in range(691100,691110)}
    repeats = rows("repeated.csv")
    check(len(repeats) == 210 and {(r["name"], int(r["n"]), int(r["seed"])) for r in repeats}
          == expected, "Missing or duplicate training subset")
    print("Verified 93 archived configurations and 210 repetition keys. No models refitted.")


if __name__ == "__main__":
    main()
