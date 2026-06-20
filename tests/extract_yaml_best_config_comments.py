"""Extract model-level experimental comments from canonical SOCTRA YAML files."""

import argparse
import ast
import csv
import re
from collections import Counter
from pathlib import Path


CANONICAL_RE = re.compile(
    r"^config_(escalada|reportado)_(A_C|A|C)_(orig|std)(_(coste|costes|AMLP))?\.yaml$"
)

LSE_CONFIG_KEYS = [
    "base_learner",
    "input_size",
    "alpha",
    "beta",
    "QC",
    "Q_RB_S",
    "Q_RB_C",
    "num_experts",
]

BASELEARNER_KEYS = ["model_type", "task", "output_act"]

NEW_FIXED_COLUMNS = [
    "lse_base_learner",
    "lse_input_size",
    "lse_alpha",
    "lse_beta",
    "lse_QC",
    "lse_Q_RB_S",
    "lse_Q_RB_C",
    "lse_num_experts",
    "problem_cost_neg",
    "problem_cost_pos",
    "problem_class_cost",
    "baselearner_type",
    "baselearner_model_type",
    "baselearner_task",
    "baselearner_output_act",
    "calibrated_inner_model_name",
]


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


def parse_scalar_value(raw):
    """Parse simple YAML-like scalar values from comment lines."""
    value = strip_inline_comment(raw)
    lowered = value.lower()
    if lowered in ("null", "none", "~"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False

    if value.startswith("[") and value.endswith("]"):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def format_csv_value(value):
    """Format parsed values consistently for CSV output."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(format_csv_value(item) for item in value) + "]"
    return str(value)


def canonical_inner_model_name(name):
    """Normalize inner model aliases while keeping readable names."""
    if not name:
        return ""
    lowered = str(name).lower()
    if lowered in ("xgb", "xgboost"):
        return "xgb"
    if lowered in ("rf", "randomforest", "random_forest"):
        return "rf"
    if lowered in ("lgbm", "lightgbm"):
        return "lgbm"
    if lowered in ("logreg", "logisticregression", "logistic_regression"):
        return "logreg"
    return str(name)


def infer_problem_class_cost(problem, cost_mode):
    """Return default class costs from problem and cost mode."""
    if cost_mode == "symmetric":
        return [1.0, 1.0]
    if problem == "escalada":
        return [1.0, 3.0]
    if problem == "reportado":
        return [2.0, 1.0]
    return ["", ""]


def parse_key_value_line(line):
    """Parse a simple key: value comment line."""
    match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*?)\s*$", line)
    if not match:
        return None, None
    if match.group(2).strip() == "":
        return None, None
    return match.group(1), parse_scalar_value(match.group(2))


def detect_comment_section(line):
    """Detect high-level sections inside model comment blocks."""
    stripped = line.strip()
    lowered = stripped.lower()

    if not stripped:
        return None, None
    if "costes usados" in lowered or "costs used" in lowered:
        return "costs", None

    inner_match = re.match(
        r"(?i)^base\s+(xgboost|xgb|randomforest|rf|lightgbm|lgbm|logreg|logisticregression)\s*:",
        stripped,
    )
    if inner_match:
        return "inner", canonical_inner_model_name(inner_match.group(1))

    base_match = re.match(
        r"(?i)^(?:mejor\s+configuraci[oó]n\s+de\s+)?base\s*learner\s+([A-Za-z0-9_]+)\s*:",
        stripped,
    )
    if base_match:
        return "baselearner", base_match.group(1)

    if re.match(r"(?i)^mejor\s+configuraci[oó]n\s+de\s+baselearner", stripped):
        return "baselearner", None

    if "lsensemble" in lowered or re.match(r"(?i)^mejor\s+configuraci[oó]n(?:\s+observada)?\s*:", stripped):
        return "lse", None

    return None, None


def extract_lse_structured_comment(comment):
    """Extract structured LSEnsemble configuration from the preceding comment."""
    sections = {
        "lse": {},
        "costs": {},
        "baselearner": {},
        "inner": {},
        "baselearner_type": "",
        "inner_model_name": "",
        "inner_header": "",
    }
    current_section = None

    for line in comment.splitlines():
        section, section_value = detect_comment_section(line)
        if section:
            current_section = section
            if section == "baselearner" and section_value:
                sections["baselearner_type"] = section_value
            if section == "inner":
                sections["inner_model_name"] = section_value
                sections["inner_header"] = line.strip().rstrip(":")
            continue

        key, value = parse_key_value_line(line)
        if not key:
            continue

        if key == "class_cost":
            sections["costs"][key] = value
            continue

        if key in LSE_CONFIG_KEYS:
            sections["lse"][key] = value
            continue

        if key in BASELEARNER_KEYS:
            sections["baselearner"][key] = value
            if key == "model_type" and not sections["inner_model_name"]:
                sections["inner_model_name"] = canonical_inner_model_name(value)
            continue

        if current_section == "inner":
            sections["inner"][key] = value
            continue

        if current_section == "baselearner" and sections["baselearner"].get("model_type"):
            sections["inner"][key] = value

    return sections


def build_structured_columns(row, structured, problem, cost_mode):
    """Build additional CSV columns without changing existing fields."""
    extra = {}
    lse = structured["lse"]
    baselearner = structured["baselearner"]
    costs = structured["costs"]
    inner = structured["inner"]

    for key in LSE_CONFIG_KEYS:
        column = "lse_base_learner" if key == "base_learner" else f"lse_{key}"
        extra[column] = format_csv_value(lse.get(key, ""))

    if not extra["lse_base_learner"]:
        extra["lse_base_learner"] = row.get("base_learner", "")

    class_cost = costs.get("class_cost")
    if class_cost is None:
        class_cost = infer_problem_class_cost(problem, cost_mode)

    extra["problem_class_cost"] = format_csv_value(class_cost)
    if isinstance(class_cost, list) and len(class_cost) >= 2:
        extra["problem_cost_neg"] = format_csv_value(class_cost[0])
        extra["problem_cost_pos"] = format_csv_value(class_cost[1])
    else:
        extra["problem_cost_neg"] = ""
        extra["problem_cost_pos"] = ""

    extra["baselearner_type"] = (
        structured["baselearner_type"] or row.get("base_learner", "") or extra["lse_base_learner"]
    )
    extra["baselearner_model_type"] = format_csv_value(
        baselearner.get("model_type", row.get("lse_base_model", ""))
    )
    extra["baselearner_task"] = format_csv_value(baselearner.get("task", ""))
    extra["baselearner_output_act"] = format_csv_value(baselearner.get("output_act", ""))
    extra["calibrated_inner_model_name"] = canonical_inner_model_name(
        structured["inner_model_name"] or extra["baselearner_model_type"]
    )

    if row.get("base_learner") == "CalibratedBooster":
        for key, value in inner.items():
            extra[f"calibrated_inner_{key}"] = format_csv_value(value)

    return extra


def print_summary(row):
    """Print a readable summary for one inventory row."""
    inner_model = row.get("calibrated_inner_model_name", "") or row.get("lse_base_model", "")
    if row.get("base_learner") == "CalibratedBooster" and inner_model:
        base_learner_label = f"CalibratedBooster({inner_model})"
    else:
        base_learner_label = row.get("base_learner", "")

    print("=" * 80)
    print("Resumen de configuración")
    print("=" * 80)
    print(f"YAML fuente      : {row.get('source_yaml', '')}")
    print(f"Modelo           : {row.get('model_block_name', '')}")
    print(f"Problema         : {row.get('problem', '')}")
    print(f"Features         : {row.get('feature_set', '')}")
    print(f"Etiquetas        : {row.get('label_mode', '')}")
    print(f"Costes           : {row.get('cost_mode', '')}")
    print(f"Familia modelo   : {row.get('model_family', '')}")
    print(f"Base learner     : {base_learner_label}")
    print()
    print("Prestaciones recogidas")
    print("-" * 80)
    print(f"BayesBenefit     : {row.get('BayesBenefit', '')}")
    print(f"BA               : {row.get('BA', '')}")
    print(f"pD               : {row.get('pD', '')}")
    print(f"pFA              : {row.get('pFA', '')}")
    print()
    print("Costes usados")
    print("-" * 80)
    print(
        f"{row.get('problem', '')}: neg={row.get('problem_cost_neg', '')}, "
        f"pos={row.get('problem_cost_pos', '')}"
    )
    print(f"class_cost equivalente: {row.get('problem_class_cost', '')}")

    if row.get("model_family") != "LSEnsemble":
        return

    print()
    print("Mejor configuración observada de LSEnsemble")
    print("-" * 80)
    for column in [
        "lse_base_learner",
        "lse_input_size",
        "lse_alpha",
        "lse_beta",
        "lse_QC",
        "lse_Q_RB_S",
        "lse_Q_RB_C",
        "lse_num_experts",
    ]:
        label = column.replace("lse_", "")
        print(f"{label}: {row.get(column, '')}")

    print()
    print("Mejor configuración del base learner")
    print("-" * 80)
    print(f"Base learner {row.get('baselearner_type', '')}:")
    print(f"model_type: {row.get('baselearner_model_type', '')}")
    print(f"task: {row.get('baselearner_task', '')}")
    print(f"output_act: {row.get('baselearner_output_act', '')}")

    inner_columns = sorted(
        column for column in row if column.startswith("calibrated_inner_")
        and column != "calibrated_inner_model_name"
        and row.get(column, "") != ""
    )
    if inner_columns:
        print()
        print("Modelo interno de CalibratedBooster")
        print("-" * 80)
        print(f"Base {row.get('calibrated_inner_model_name', '')}:")
        for column in inner_columns:
            print(f"{column.replace('calibrated_inner_', '')}: {row.get(column, '')}")


def row_matches_summary_query(row, query):
    """Return whether a row matches the optional comma-separated summary query."""
    if not query:
        return False
    parts = [part.strip() for part in query.split(",")]
    if len(parts) != 5:
        raise SystemExit("--summary-query must be: problem,feature_set,label_mode,cost_mode,model_family")
    keys = ["problem", "feature_set", "label_mode", "cost_mode", "model_family"]
    return all(row.get(key, "") == value for key, value in zip(keys, parts))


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
parser.add_argument(
    "--summary-query",
    default="",
    help="Optional query: problem,feature_set,label_mode,cost_mode,model_family",
)
args = parser.parse_args()

input_dir = Path(args.input_dir)
output_path = Path(args.output)
rows = []
family_counter = Counter()
lse_counter = Counter()
dynamic_columns = []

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

        if model_family == "LSEnsemble":
            structured = extract_lse_structured_comment(comment)
            structured_columns = build_structured_columns(row, structured, problem, cost_mode)
        else:
            structured_columns = {
                column: "" for column in NEW_FIXED_COLUMNS
            }

        for column, value in structured_columns.items():
            row[column] = value
            if column.startswith("calibrated_inner_") and column not in dynamic_columns:
                dynamic_columns.append(column)

        rows.append(row)
        family_counter[model_family] += 1
        if model_family == "LSEnsemble":
            lse_counter[(base_learner, lse_base_model)] += 1
        count += 1

    print(f"{path.name}: extracted {count} models")

output_path.parent.mkdir(parents=True, exist_ok=True)
old_fieldnames = [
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
]
fieldnames = old_fieldnames + NEW_FIXED_COLUMNS
for column in sorted(dynamic_columns):
    if column not in fieldnames:
        fieldnames.append(column)

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=fieldnames,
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

if args.summary_query:
    summary_rows = [
        row for row in rows
        if row_matches_summary_query(row, args.summary_query)
        and "missing_metrics" not in row.get("warning", "").split(";")
    ]
    print(f"Summary matches: {len(summary_rows)}")
    for row in summary_rows:
        print_summary(row)
