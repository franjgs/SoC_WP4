"""Extract model-level experimental comments from canonical SOCTRA YAML files."""

import argparse
import csv
import re
from collections import Counter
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
    name_lower = name.lower()
    block_lower = block.lower()

    if name == "MLPBayesBinW" or "mlpbayesbinw" in name_lower:
        return ""

    if "lsensemble" in name_lower:
        return "LSEnsemble"
    if "randomforest" in name_lower or "random forest" in name_lower:
        return "RF"
    if "lgbm" in name_lower or "lightgbm" in name_lower:
        return "LGBM"
    if "xgb" in name_lower or "xgboost" in name_lower:
        return "XGBoost"
    if "logisticregression" in name_lower or "logreg" in name_lower:
        return "LR"

    class_match = re.search(r"(?im)^\s*class\s*:\s*['\"]?([^'\"\n#]+)", block)
    class_value = class_match.group(1).strip().lower() if class_match else block_lower

    if "mlpbayesbinw" in class_value:
        return ""
    if "lsensemble" in class_value or "labelswitching" in class_value:
        return "LSEnsemble"
    if "randomforest" in class_value:
        return "RF"
    if "lgbm" in class_value or "lightgbm" in class_value:
        return "LGBM"
    if "xgb" in class_value or "xgboost" in class_value:
        return "XGBoost"
    if "logisticregression" in class_value:
        return "LR"
    return ""


def strip_inline_comment(value):
    cleaned = value.split("#", 1)[0].strip()
    if cleaned.startswith(("'", '"')) and cleaned.endswith(("'", '"')):
        cleaned = cleaned[1:-1]
    return cleaned


def extract_lse_base_learner(block, comment):
    match = re.search(r"(?im)^\s*base_learner\s*:\s*([^#\n]+)", block)
    if match:
        return strip_inline_comment(match.group(1))

    match = re.search(r"(?im)^\s*#\s*base_learner\s*:\s*([^#\n]+)", comment)
    if match:
        return strip_inline_comment(match.group(1))

    match = re.search(r"(?i)base learner\s+([A-Za-z0-9_]+)", comment)
    if match:
        return match.group(1)
    return ""


def extract_lse_base_model(block, comment, base_learner):
    if base_learner != "CalibratedBooster":
        return ""

    lines = block.splitlines()
    in_calibrated = False
    calibrated_indent = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        indent = line_indent(line)
        if re.match(r"^CalibratedBooster\s*:\s*(#.*)?$", stripped):
            in_calibrated = True
            calibrated_indent = indent
            continue

        if in_calibrated and calibrated_indent is not None and indent <= calibrated_indent:
            in_calibrated = False

        if in_calibrated:
            match = re.match(r"model_type\s*:\s*([^#\n]+)", stripped)
            if match:
                return strip_inline_comment(match.group(1)).lower()

    match = re.search(r"(?im)^\s*model_type\s*:\s*([^#\n]+)", block)
    if match:
        return strip_inline_comment(match.group(1)).lower()

    match = re.search(r"(?im)^\s*model_type\s*:\s*([^#\n]+)", comment)
    if match:
        return strip_inline_comment(match.group(1)).lower()
    return ""


def infer_lse_from_name_or_comment(name, comment, base_learner, lse_base_model):
    combined = f"{name}\n{comment}".lower()

    if base_learner and lse_base_model:
        return base_learner, lse_base_model
    if base_learner and base_learner != "CalibratedBooster":
        return base_learner, lse_base_model

    if "xgb" in combined or "xgboost" in combined:
        return "CalibratedBooster", lse_base_model or "xgb"
    if "lgbm" in combined or "lightgbm" in combined:
        return "CalibratedBooster", lse_base_model or "lgbm"
    if "_rf_" in combined or "randomforest" in combined or "random forest" in combined:
        return "CalibratedBooster", lse_base_model or "rf"
    if "_lr_" in combined or "logreg" in combined:
        return base_learner or "LogReg", lse_base_model

    return base_learner, lse_base_model


parser = argparse.ArgumentParser(
    description="Build an inventory of best-configuration comments from canonical YAML files."
)
parser.add_argument("--input-dir", default="config_resource_ready")
parser.add_argument("--output", default="docs/best_configurations_inventory.csv")
args = parser.parse_args()

input_dir = Path(args.input_dir)
output_path = Path(args.output)
rows = []
family_counter = Counter()
lse_counter = Counter()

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

        model_family = infer_model_family(model_name, block)
        if model_family not in ("RF", "LGBM", "LR", "XGBoost", "LSEnsemble"):
            continue

        base_learner = ""
        lse_base_model = ""
        warning = ""
        if model_family == "LSEnsemble":
            base_learner = extract_lse_base_learner(block, comment)
            lse_base_model = extract_lse_base_model(block, comment, base_learner)
            base_learner, lse_base_model = infer_lse_from_name_or_comment(
                model_name, comment, base_learner, lse_base_model
            )
            if not base_learner:
                warning = "missing_lse_base_learner"

        bayes_benefit = extract_metric(metric_text, ["BayesBenefit", "B_B", "BB"])
        ba = extract_metric(metric_text, ["BA"])
        pd = extract_metric(metric_text, ["pD"])
        pfa = extract_metric(metric_text, ["pFA"])
        if not any([bayes_benefit, ba, pd, pfa]):
            warning = ";".join(part for part in [warning, "missing_metrics"] if part)

        row = {
            "source_yaml": path.name,
            "model_block_name": model_name,
            "problem": problem,
            "feature_set": feature_set,
            "label_mode": label_mode,
            "suffix": suffix,
            "cost_mode": cost_mode,
            "model_family": model_family,
            "base_learner": base_learner,
            "lse_base_model": lse_base_model,
            "BayesBenefit": bayes_benefit,
            "BA": ba,
            "pD": pd,
            "pFA": pfa,
            "warning": warning,
            "reference_yaml": "true" if "_AMLP.yaml" in path.name else "false",
            "comment_block": comment,
        }
        rows.append(row)
        family_counter[model_family] += 1
        if model_family == "LSEnsemble":
            lse_counter[(base_learner, lse_base_model)] += 1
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
            "lse_base_model",
            "BayesBenefit",
            "BA",
            "pD",
            "pFA",
            "warning",
            "reference_yaml",
            "comment_block",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Total models extracted: {len(rows)}")
print(f"Inventory written: {output_path}")
print("Count by model_family:")
for key, value in sorted(family_counter.items()):
    print(f"  {key}: {value}")
print("LSEnsemble count by base_learner/lse_base_model:")
for key, value in sorted(lse_counter.items()):
    base_learner, lse_base_model = key
    print(f"  {base_learner or '<missing>'}/{lse_base_model or '<empty>'}: {value}")
print(f"reference_yaml true: {sum(1 for row in rows if row['reference_yaml'] == 'true')}")
