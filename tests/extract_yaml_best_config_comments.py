"""Extract model-level experimental comments from canonical SOCTRA YAML files."""

import argparse
import ast
import csv
import re
from collections import Counter
from pathlib import Path

import yaml


CANONICAL_RE = re.compile(
    r"^config_(escalada|reportado)_(A_C|A|C)_(orig|std)(_(coste|costes|AMLP))?\.yaml$"
)

EXCLUDED_PERFORMANCE_YAMLS = {
    "config_escalada_A_orig_AMLP.yaml",
}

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

AMLP_FIXED_KEYS = [
    "hidden_size",
    "activation_fn",
    "output_act",
    "drop_out",
    "debug",
    "optim",
    "n_epoch",
    "mode",
    "n_batch",
    "learning_rate",
    "weight_decay",
    "early_stopping",
    "es_patience",
    "es_tol",
    "lbfgs_max_iter",
    "lbfgs_max_eval",
]

AMLP_WARM_START_FIXED_KEYS = [
    "optim",
    "n_epoch",
    "learning_rate",
    "weight_decay",
    "debug",
]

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
    "amlp_hidden_size",
    "amlp_activation_fn",
    "amlp_output_act",
    "amlp_drop_out",
    "amlp_debug",
    "amlp_optim",
    "amlp_n_epoch",
    "amlp_mode",
    "amlp_n_batch",
    "amlp_learning_rate",
    "amlp_weight_decay",
    "amlp_early_stopping",
    "amlp_es_patience",
    "amlp_es_tol",
    "amlp_lbfgs_max_iter",
    "amlp_lbfgs_max_eval",
    "amlp_warm_start_optim",
    "amlp_warm_start_n_epoch",
    "amlp_warm_start_learning_rate",
    "amlp_warm_start_weight_decay",
    "amlp_warm_start_debug",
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


def find_balanced_braces(text, start):
    """Return the balanced brace expression starting at start, if present."""
    depth = 0
    in_string = None
    escaped = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == in_string:
                in_string = None
            continue
        if char in ("'", '"'):
            in_string = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return ""


def parse_mapping_text(text):
    """Parse a Python-like or YAML mapping without using eval."""
    if not text:
        return {}
    try:
        parsed = ast.literal_eval(text)
        return parsed if isinstance(parsed, dict) else {}
    except (SyntaxError, ValueError):
        pass
    try:
        parsed = yaml.safe_load(text)
        return parsed if isinstance(parsed, dict) else {}
    except yaml.YAMLError:
        return {}


def extract_indented_yaml_block(text, key):
    """Extract an indented YAML block for a mapping key."""
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if not re.match(r"^\s*" + re.escape(key) + r"\s*:\s*(#.*)?$", line):
            continue
        base_indent = line_indent(line)
        captured = [line]
        for child in lines[idx + 1:]:
            if child.strip() and line_indent(child) <= base_indent:
                break
            captured.append(child)
        try:
            parsed = yaml.safe_load("\n".join(captured))
        except yaml.YAMLError:
            return {}
        if isinstance(parsed, dict) and isinstance(parsed.get(key), dict):
            return parsed[key]
    return {}


def extract_active_base_learner_config(text):
    """Extract active_base_learner_config from YAML or Python-like text."""
    marker = "active_base_learner_config"
    marker_idx = text.find(marker)
    if marker_idx == -1:
        return {}

    colon_idx = text.find(":", marker_idx)
    if colon_idx == -1:
        return {}

    remainder = text[colon_idx + 1:].lstrip()
    if remainder.startswith("{"):
        mapping_text = find_balanced_braces(remainder, 0)
        return parse_mapping_text(mapping_text)

    return extract_indented_yaml_block(text, marker)


def parse_model_block_yaml(block):
    """Parse one YAML model block in a tolerant way."""
    try:
        parsed = yaml.safe_load(block)
    except yaml.YAMLError:
        return {}
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    return {}


def extract_params_from_model_block(block):
    """Extract params from the active YAML model block."""
    parsed = parse_model_block_yaml(block)
    params = parsed.get("params", {}) if isinstance(parsed, dict) else {}
    return params if isinstance(params, dict) else {}


def extract_active_base_learner_from_model_block(block):
    """Extract params.base_learner from the active YAML model block."""
    params = extract_params_from_model_block(block)
    value = params.get("base_learner", "")
    return str(value) if value else ""


def extract_active_base_learner_config_from_model_block(block, base_learner):
    """Extract params.base_learner_configs[base_learner] from the YAML model block."""
    params = extract_params_from_model_block(block)
    configs = params.get("base_learner_configs", {})
    if not isinstance(configs, dict):
        return {}
    active_config = configs.get(base_learner, {})
    return active_config if isinstance(active_config, dict) else {}


def flatten_mapping(mapping, prefix=""):
    """Flatten nested dictionaries using underscore-separated keys."""
    flattened = {}
    if not isinstance(mapping, dict):
        return flattened
    for key, value in mapping.items():
        if key == "class_cost":
            continue
        flat_key = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(flatten_mapping(value, flat_key))
        else:
            flattened[flat_key] = value
    return flattened


def build_baselearner_config_columns(active_config):
    """Build generic baselearner_config_* columns from an active base learner config."""
    extra = {}
    for key, value in flatten_mapping(active_config).items():
        extra[f"baselearner_config_{key}"] = format_csv_value(value)
    return extra


def detect_comment_section(line):
    """Detect high-level sections inside model comment blocks."""
    stripped = line.strip()
    lowered = stripped.lower()

    if not stripped:
        return None, None
    if "costes usados" in lowered or "costs used" in lowered:
        return "costs", None
    if re.match(r"(?i)^warm\s+start\s+AMLP\s*:", stripped):
        return "amlp_warm_start", None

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
        "amlp": {},
        "amlp_warm_start": {},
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

        if current_section == "amlp_warm_start":
            sections["amlp_warm_start"][key] = value
            continue

        if (
            current_section == "baselearner"
            and str(sections["baselearner_type"]).lower() == "amlp"
        ) or key in AMLP_FIXED_KEYS:
            sections["amlp"][key] = value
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


def merge_calibrated_active_config(structured, active_config):
    """Merge active CalibratedBooster config into structured data."""
    if not isinstance(active_config, dict):
        return

    model_params = active_config.get("model_params")
    for key in BASELEARNER_KEYS:
        if key in active_config:
            structured["baselearner"][key] = active_config[key]
    if active_config.get("model_type"):
        structured["inner_model_name"] = canonical_inner_model_name(active_config.get("model_type"))
    if isinstance(model_params, dict):
        structured["inner"] = dict(model_params)


def merge_amlp_active_config(structured, active_config, prefer_active=False):
    """Merge active AMLP config into structured data."""
    if not isinstance(active_config, dict):
        return

    warm_start = active_config.get("warm_start")
    if prefer_active:
        structured["amlp"] = {}
        structured["amlp_warm_start"] = {}

    for key, value in active_config.items():
        if key in ("class_cost", "warm_start"):
            continue
        if prefer_active:
            structured["amlp"][key] = value
        else:
            structured["amlp"].setdefault(key, value)

    if isinstance(warm_start, dict):
        for key, value in warm_start.items():
            if prefer_active:
                structured["amlp_warm_start"][key] = value
            else:
                structured["amlp_warm_start"].setdefault(key, value)


def build_amlp_columns(structured):
    """Build AMLP-specific CSV columns, including dynamic keys."""
    extra = {}
    for key in AMLP_FIXED_KEYS:
        extra[f"amlp_{key}"] = format_csv_value(structured["amlp"].get(key, ""))
    for key in AMLP_WARM_START_FIXED_KEYS:
        extra[f"amlp_warm_start_{key}"] = format_csv_value(
            structured["amlp_warm_start"].get(key, "")
        )

    for key, value in structured["amlp"].items():
        extra.setdefault(f"amlp_{key}", format_csv_value(value))
    for key, value in structured["amlp_warm_start"].items():
        extra.setdefault(f"amlp_warm_start_{key}", format_csv_value(value))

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
    if row.get("base_learner") == "AMLP":
        for key in AMLP_FIXED_KEYS:
            print(f"{key}: {row.get('amlp_' + key, '')}")
        warm_columns = [
            "amlp_warm_start_" + key for key in AMLP_WARM_START_FIXED_KEYS
            if row.get("amlp_warm_start_" + key, "") != ""
        ]
        if warm_columns:
            print()
            print("Warm start AMLP")
            print("-" * 80)
            for column in warm_columns:
                print(f"{column.replace('amlp_warm_start_', '')}: {row.get(column, '')}")
        return

    if row.get("base_learner") != "CalibratedBooster":
        config_columns = sorted(
            column for column in row
            if column.startswith("baselearner_config_") and row.get(column, "") != ""
        )
        if config_columns:
            print()
            print("Configuración activa del base learner")
            print("-" * 80)
            print(f"Base learner {row.get('base_learner', '')}:")
            for column in config_columns:
                print(f"{column.replace('baselearner_config_', '')}: {row.get(column, '')}")
        return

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
parser.add_argument(
    "--include-excluded",
    action="store_true",
    help="Include technical YAMLs excluded from the default performance inventory.",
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
    if path.name in EXCLUDED_PERFORMANCE_YAMLS and not args.include_excluded:
        print(f"Skipping excluded YAML: {path.name}")
        continue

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
            base_learner = extract_active_base_learner_from_model_block(block)
            if not base_learner:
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
            if base_learner:
                structured["lse"]["base_learner"] = base_learner
                structured["baselearner_type"] = base_learner
            active_config = extract_active_base_learner_config_from_model_block(block, base_learner)
            if base_learner == "AMLP":
                if active_config:
                    merge_amlp_active_config(structured, active_config, prefer_active=True)
                else:
                    active_config = extract_active_base_learner_config(comment) or extract_active_base_learner_config(block)
                    merge_amlp_active_config(structured, active_config)
            elif base_learner == "CalibratedBooster" and active_config:
                merge_calibrated_active_config(structured, active_config)
            structured_columns = build_structured_columns(row, structured, problem, cost_mode)
            structured_columns.update(build_baselearner_config_columns(active_config))
            if base_learner == "AMLP":
                structured_columns.update(build_amlp_columns(structured))
        else:
            structured_columns = {
                column: "" for column in NEW_FIXED_COLUMNS
            }

        for column, value in structured_columns.items():
            row[column] = value
            if column.startswith("calibrated_inner_") and column not in dynamic_columns:
                dynamic_columns.append(column)
            if column.startswith("amlp_") and column not in NEW_FIXED_COLUMNS and column not in dynamic_columns:
                dynamic_columns.append(column)
            if column.startswith("baselearner_config_") and column not in dynamic_columns:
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
