"""Extract model-level experimental comments from canonical SOCTRA YAML files."""

import argparse
import csv
import re
from pathlib import Path


CANONICAL_RE = re.compile(
    r"^config_(escalada|reportado)_(A_C|A|C)_(orig|std)(_(coste|costes|AMLP))?\.yaml$"
)


def parse_yaml_name(name):
    match = CANONICAL_RE.match(name)
    if not match:
        return None
    problem = match.group(1)
    feature_set = match.group(2).replace("_", "+")
    label_mode = match.group(3)
    suffix = match.group(5) or ""
    cost_mode = "asymmetric" if suffix in ("coste", "costes") else "symmetric"
    return problem, feature_set, label_mode, suffix, cost_mode


def clean_name(raw):
    value = raw.strip()
    value = value.split("#", 1)[0].strip()
    if value.startswith(("'", '"')) and value.endswith(("'", '"')):
        value = value[1:-1]
    return value


def line_indent(line):
    return len(line) - len(line.lstrip(" "))


def collect_comment_block(lines, name_idx):
    collected = []
    idx = name_idx - 1
    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped:
            collected.append(lines[idx])
            idx -= 1
            continue
        if stripped.startswith("#"):
            collected.append(lines[idx])
            idx -= 1
            continue
        break

    collected.reverse()
    while collected and not collected[0].strip():
        collected.pop(0)
    while collected and not collected[-1].strip():
        collected.pop()

    cleaned = []
    for line in collected:
        stripped = line.strip()
        if stripped.startswith("#"):
            stripped = stripped[1:]
            if stripped.startswith(" "):
                stripped = stripped[1:]
        cleaned.append(stripped)
    return "\n".join(cleaned)


def collect_model_block(lines, name_idx):
    current_indent = line_indent(lines[name_idx])
    block = [lines[name_idx]]
    for idx in range(name_idx + 1, len(lines)):
        line = lines[idx]
        stripped = line.strip()
        if stripped and line_indent(line) <= current_indent and re.match(r"^\s*-\s+name:\s*", line):
            break
        if stripped and line_indent(line) < current_indent:
            break
        block.append(line)
    return "".join(block)


def extract_metric(text, names):
    for name in names:
        pattern = re.compile(
            r"(?i)(?:^|[^A-Za-z0-9_])" + re.escape(name) + r"\s*[:=]\s*([-+]?\d+(?:[\.,]\d+)?)"
        )
        match = pattern.search(text)
        if match:
            return match.group(1).replace(",", ".")
    return ""


def infer_model_family(name, block):
    combined = f"{name}\n{block}".lower()
    if "lsensemble" in combined or "labelswitching" in combined:
        return "LSEnsemble"
    if "randomforest" in combined or "random forest" in combined:
        return "RF"
    if "lgbm" in combined or "lightgbm" in combined:
        return "LGBM"
    if "xgb" in combined or "xgboost" in combined:
        return "XGBoost"
    if "mlpbayes" in combined or "bayesian mlp" in combined:
        return "BayesianMLP"
    if "svm" in combined or "svc" in combined:
        return "SVM"
    if "logisticregression" in combined or "logreg" in combined or "logistic regression" in combined:
        return "LR"
    if "mlpclassifier" in combined or "amlp" in combined or "damlp" in combined:
        return "MLP"
    return ""


def extract_base_learner(block, comment):
    combined = f"{block}\n{comment}"
    match = re.search(r"(?im)^\s*#?\s*base_learner\s*:\s*([A-Za-z0-9_]+)", combined)
    if match:
        return match.group(1)
    match = re.search(r"(?i)base learner\s+([A-Za-z0-9_]+)", combined)
    if match:
        return match.group(1)
    return ""


parser = argparse.ArgumentParser(
    description="Build an inventory of best-configuration comments from canonical YAML files."
)
parser.add_argument("--input-dir", default="config_resource_ready")
parser.add_argument("--output", default="docs/best_configurations_inventory.csv")
args = parser.parse_args()

input_dir = Path(args.input_dir)
output_path = Path(args.output)
rows = []

if not input_dir.exists():
    raise SystemExit(f"Input directory not found: {input_dir}")

for path in sorted(input_dir.glob("*.yaml")):
    parsed = parse_yaml_name(path.name)
    if not parsed:
        continue

    problem, feature_set, label_mode, suffix, cost_mode = parsed
    lines = path.read_text(encoding="utf-8").splitlines(True)
    count = 0

    for idx, line in enumerate(lines):
        match = re.match(r"^\s*-\s+name:\s*(.+?)\s*$", line)
        if not match:
            continue

        model_name = clean_name(match.group(1))
        comment = collect_comment_block(lines, idx)
        block = collect_model_block(lines, idx)
        metric_text = comment

        row = {
            "source_yaml": path.name,
            "model_block_name": model_name,
            "problem": problem,
            "feature_set": feature_set,
            "label_mode": label_mode,
            "suffix": suffix,
            "cost_mode": cost_mode,
            "model_family": infer_model_family(model_name, block),
            "base_learner": extract_base_learner(block, comment),
            "BA": extract_metric(metric_text, ["BA"]),
            "BayesBenefit": extract_metric(metric_text, ["BayesBenefit", "B_B", "BB"]),
            "pD": extract_metric(metric_text, ["pD"]),
            "pFA": extract_metric(metric_text, ["pFA"]),
            "comment_block": comment,
        }
        rows.append(row)
        count += 1

    print(f"{path.name}: extracted {count} models")

output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=[
            "source_yaml",
            "model_block_name",
            "problem",
            "feature_set",
            "label_mode",
            "suffix",
            "cost_mode",
            "model_family",
            "base_learner",
            "BA",
            "BayesBenefit",
            "pD",
            "pFA",
            "comment_block",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Total models extracted: {len(rows)}")
print(f"Inventory written: {output_path}")
