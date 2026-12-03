"""Run the numerical analyses in an isolated work tree, without building slides.

Examples (paths are relative to the checkout, not the current directory):
    python scripts/run_science.py --check
    python scripts/run_science.py --stage all
    python scripts/run_science.py --stage primary --data-dir ../data

Raw PSV files are never changed. They are hard-linked into the work tree when
possible, copied otherwise. Fresh analyses verify their exact original manifest.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"A": 20336, "B": 20000}
EXPECTED_MANIFEST = "15703baf9b00003e3bbbc814c7bd78e95f85761cc29a93ace4ae66b38d95c241"
HEADER = "HR O2Sat Temp SBP MAP DBP Resp EtCO2 BaseExcess HCO3 FiO2 pH PaCO2 SaO2 AST BUN Alkalinephos Calcium Chloride Creatinine Bilirubin_direct Glucose Lactate Magnesium Phosphate Potassium Bilirubin_total TroponinI Hct Hgb PTT WBC Fibrinogen Platelets Age Gender Unit1 Unit2 HospAdmTime ICULOS SepsisLabel".split()
DEPENDENCIES = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib",
                "scikit-learn": "sklearn", "xgboost": "xgboost", "joblib": "joblib", "threadpoolctl": "threadpoolctl"}
STAGES = {
    "primary": [
        ["audit_data.py"], ["plot_audit.py"], ["prepare_data.py"],
        ["fit_models.py"], ["mine_rules.py"], ["mine_temporal.py"], ["verify_pipeline.py"],
        ["build_report.py", "--figures-only"],
    ],
    "secondary": [["run_secondary_profiles.py"], ["run_secondary_48h.py"], ["verify_secondary.py"]],
    "classification": [["classification_data.py"], ["classification_models.py", "--rerun"], ["verify_classification.py"]],
    "extensions": [
        ["extension_matching.py"], ["extension_rule_transport.py"],
        ["extension_profiles.py", "--variant", "all"], ["extension_profiles_verify.py"], ["extension_profiles_report.py"],
        ["extension_transfer.py"], ["extension_transfer_verify.py"], ["extension_adaptation.py"],
        ["extension_alerts.py"], ["extension_simple_baselines.py"],
        ["extension_temporal.py", "--rerun"], ["extension_temporal_verify.py"], ["extension_temporal_report.py"],
        ["extension_clock.py", "--rerun"], ["extension_clock_verify.py"], ["extension_clock_report.py"],
        ["extension_conditional_ranking.py"], ["verify_extension_replays.py"],
    ],
}
PRIMARY_INPUTS = ["derived/primary_features.npz", "derived/prepared.npz",
                  "reports/features/preprocessing.json", "reports/cohorts/patient_splits.csv",
                  "reports/audit/summary.json", "reports/audit/patient_summary.csv",
                  "reports/models/summary.json", "reports/models/assignments.csv",
                  "reports/rules/summary.json", "reports/temporal/summary.json"]
PREREQUISITES = {
    "primary": [],
    "secondary": PRIMARY_INPUTS + ["derived/models/pca.npz"],
    "classification": ["reports/audit/summary.json", "reports/audit/patient_summary.csv", "reports/cohorts/patient_splits.csv"],
    "extensions": PRIMARY_INPUTS + ["derived/classification/X.npy", "derived/classification/y.npy",
                                     "derived/classification/metadata.json", "derived/classification/models_splits.npz",
                                     "derived/classification/models_preprocessing.npz",
                                     "derived/classification/validation_scores.npz", "derived/classification/confirmation_scores.npz"],
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value, root=ROOT):
    value = Path(value)
    return (root / value).resolve() if not value.is_absolute() else value.resolve()


def package_files(root=ROOT):
    package = json.loads((root / "scripts/science_package.json").read_text(encoding="utf-8"))
    return sorted(set(package["scripts"] + package["tests"] +
                      ["scripts/science_package.json", "requirements.txt", "requirements-audit.txt", "requirements-classification.txt"]))


def raw_files(data_dir):
    result = {}
    for source, expected in COUNTS.items():
        folder = data_dir / f"training_set{source}"
        files = sorted(folder.glob("*.psv"))
        if len(files) != expected:
            raise ValueError(f"{folder}: expected {expected:,} direct .psv files, found {len(files):,}.")
        with files[0].open(encoding="utf-8-sig") as handle:
            if handle.readline().strip().split("|") != HEADER:
                raise ValueError(f"Unexpected 41-column header: {files[0]}")
        result[source] = files
    return result


def preflight(data_dir, root=ROOT):
    if sys.version_info < (3, 12):
        raise ValueError("Python 3.12 or later is required; Python 3.13 was used for the original analyses.")
    files = package_files(root)
    for relative in files:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing packaged file: {path}")
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=relative)
    versions = {}
    for requirement in (root / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not requirement.strip() or requirement.startswith("#"):
            continue
        name, expected = requirement.split("==")
        module = importlib.import_module(DEPENDENCIES[name])
        actual = str(getattr(module, "__version__", metadata.version(name)))
        if actual != expected:
            raise ValueError(f"{name}: expected {expected}, found {actual}. Install requirements.txt in an isolated environment.")
        versions[name] = actual
    inputs = raw_files(data_dir)
    report = {"status": "preflight_passed", "python": sys.version.split()[0], "dependencies": versions,
              "packaged_python_files": sum(p.endswith(".py") for p in files),
              "data_dir": str(data_dir), "raw_file_counts": {s: len(v) for s, v in inputs.items()},
              "scope": "File presence, Python syntax, pinned imports, raw counts and one header per source only; no numerical verification or full raw hashing.",
              "expected_full_raw_manifest_sha256": EXPECTED_MANIFEST}
    return report, inputs


def expected_provenance(data_dir, versions, root=ROOT):
    return {"schema_version": 1, "python": sys.version.split()[0], "dependencies": versions,
            "data_dir": str(data_dir), "expected_raw_manifest_sha256": EXPECTED_MANIFEST,
            "package_sha256": {p: sha(root / p) for p in package_files(root)}}


def validate_work_dir(work_dir, data_dir, root=ROOT):
    if work_dir == root or work_dir in root.parents:
        raise ValueError("The work directory must be separate from the checkout root and its parents.")
    if work_dir == data_dir or work_dir in data_dir.parents or data_dir in work_dir.parents:
        raise ValueError("The raw data and work directories must not contain each other.")
    manifest = work_dir / "reproduction_manifest.json"
    if work_dir.exists() and any(work_dir.iterdir()) and not manifest.exists():
        raise ValueError("Existing nonempty work directory has no reproduction manifest; select a new empty --work-dir.")


def check_provenance(saved, expected):
    if saved != expected:
        changed = [key for key in expected if saved.get(key) != expected[key]]
        raise ValueError("Work-tree provenance changed (" + ", ".join(changed) + "). Select a new --work-dir; old caches were not modified.")


def stage_package(work_dir, data_dir, versions, inputs, root=ROOT):
    validate_work_dir(work_dir, data_dir, root)
    expected = expected_provenance(data_dir, versions, root)
    manifest = work_dir / "reproduction_manifest.json"
    if manifest.exists():
        check_provenance(json.loads(manifest.read_text(encoding="utf-8")), expected)
        for relative, digest in expected["package_sha256"].items():
            if not (work_dir / relative).exists() or sha(work_dir / relative) != digest:
                raise ValueError(f"Staged source changed or missing: {relative}; use a fresh work directory.")
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
        for relative in package_files(root):
            destination = work_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, destination)
        manifest.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    linked, copied = 0, 0
    for source, paths in inputs.items():
        folder = work_dir / "data" / f"training_set{source}"
        folder.mkdir(parents=True, exist_ok=True)
        for original in paths:
            destination = folder / original.name
            if destination.exists():
                if not os.path.samefile(original, destination) and sha(original) != sha(destination):
                    raise ValueError(f"Staged raw file differs: {destination}")
                continue
            try:
                os.link(original, destination)
                linked += 1
            except OSError:
                shutil.copy2(original, destination)
                copied += 1
    print(f"Prepared {work_dir}; {linked:,} raw hard links / {copied:,} copies added.", flush=True)


def check_prerequisites(stage, work_dir):
    missing = [p for p in PREREQUISITES[stage] if not (work_dir / p).is_file()]
    if missing:
        raise ValueError(f"Stage {stage} needs earlier numerical outputs in the same work tree: " + ", ".join(missing))


def protect_primary(work_dir):
    paths = set()
    for folder in ("reports/audit", "reports/cohorts", "reports/features", "reports/models", "reports/rules", "reports/temporal", "derived/models"):
        paths.update(p for p in (work_dir / folder).rglob("*") if p.is_file())
    for relative in ("derived/primary_features.npz", "derived/prepared.npz", "derived/temporal_windows.npz"):
        if (work_dir / relative).exists():
            paths.add(work_dir / relative)
    if not paths:
        raise ValueError("No primary artifacts available for secondary preservation checks.")
    current = {p.relative_to(work_dir).as_posix(): sha(p) for p in sorted(paths)}
    output = work_dir / "reports/validation/secondary_completion/primary_inputs_before.json"
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != current:
            raise ValueError("Protected primary artifacts changed since secondary work began; use a fresh work directory.")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def run_stage(stage, work_dir):
    check_prerequisites(stage, work_dir)
    if stage == "secondary":
        protect_primary(work_dir)
    output = work_dir / "reports/reproduction"
    output.mkdir(parents=True, exist_ok=True)
    for index, command in enumerate(STAGES[stage], 1):
        log = output / f"{stage}-{index:02d}-{Path(command[0]).stem}.log"
        argv = [sys.executable, "-u", str(work_dir / "scripts" / command[0]), *command[1:]]
        print(f"[{stage} {index}/{len(STAGES[stage])}] {' '.join(command)}\n  Log: {log}", flush=True)
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(argv, cwd=work_dir, stdout=handle, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            raise RuntimeError(f"{command[0]} failed with exit {result.returncode}; see {log}")
    (output / f"{stage}_complete.json").write_text(json.dumps({"stage": stage, "commands": STAGES[stage],
        "provenance_sha256": sha(work_dir / "reproduction_manifest.json"),
        "scope": "Commands completed in this isolated work tree; verifier scope and limits are in their generated reports."}, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Read-only dependency/input/syntax preflight; no model fitting or numerical verification.")
    parser.add_argument("--list", action="store_true", help="Print ordered stage commands without requiring data or scientific packages.")
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--work-dir", type=Path, default=Path("derived/reproduction"))
    args = parser.parse_args(argv)
    selected = list(STAGES) if args.stage == "all" else [args.stage]
    if args.list:
        print(json.dumps({stage: STAGES[stage] for stage in selected}, indent=2))
        return 0
    data_dir, work_dir = resolve_path(args.data_dir), resolve_path(args.work_dir)
    report, inputs = preflight(data_dir)
    print(json.dumps(report, indent=2), flush=True)
    if args.check:
        return 0
    stage_package(work_dir, data_dir, report["dependencies"], inputs)
    for stage in selected:
        run_stage(stage, work_dir)
    print(f"Completed requested stages. Recalculated reports: {work_dir / 'reports'}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, ModuleNotFoundError, metadata.PackageNotFoundError, RuntimeError) as error:
        print(f"Preflight/run failed: {error}", file=sys.stderr)
        raise SystemExit(1)
