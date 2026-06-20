"""Generate executable SOCTRA YAML configs from the best-config inventory."""

import argparse
import copy
import csv
import io
import re
import shutil
from pathlib import Path

import yaml

try:
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
except ModuleNotFoundError:
    YAML = None
    CommentedMap = None
    CommentedSeq = None


FAMILIES = ["RF", "LGBM", "XGBoost", "LR", "LSEnsemble"]
TEMPLATE_SOURCE_DEFAULT = "config/config_escalada_A_orig_AMLP.yaml"
TEMPLATE_DEFAULT = "config/templates/config_training_canonical.yaml"
OUTPUT_DIR_DEFAULT = "config/generated_from_inventory"

CLASSIC_INFRA_PARAMS = {
    "boosting_type",
    "booster",
    "class_weight",
    "colsample_bytree",
    "eval_metric",
    "force_col_wise",
    "is_unbalance",
    "n_jobs",
    "penalty",
    "random_state",
    "scale_pos_weight",
    "solver",
    "subsample",
    "tol",
    "tree_method",
    "verbosity",
}

FAMILY_NAME_PREFIX = {
    "RF": "RandomForestClassifier",
    "LGBM": "LGBMClassifier",
    "XGBoost": "XGBClassifier",
    "LR": "LogisticRegression",
    "LSEnsemble": "LSEnsemble",
}


def normalize_feature_set(value):
    """Normalize feature-set spelling for inventory lookup."""
    return value.replace("_", "+")


def feature_set_for_filename(value):
    """Convert feature-set spelling to canonical filename spelling."""
    return normalize_feature_set(value).replace("+", "_")


def parse_value(raw):
    """Parse simple scalar values from CSV or comment text."""
    if raw is None:
        return None
    value = str(raw).strip()
    if value == "":
        return None
    lowered = value.lower()
    if lowered in ("null", "none", "~"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [parse_value(part.strip()) for part in inner.split(",")]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def is_empty(value):
    """Return true for empty CSV values."""
    return value is None or str(value).strip() == ""


def singleton(value):
    """Wrap a value as a single-item dynamic parameter list."""
    return [value]


def clean_yaml_node(value):
    """Create a fresh ruamel node without inherited comments."""
    if isinstance(value, dict):
        node = CommentedMap()
        for key, item in value.items():
            node[key] = clean_yaml_node(item)
        return node
    if isinstance(value, list):
        node = CommentedSeq()
        for item in value:
            node.append(clean_yaml_node(item))
        return node
    return copy.deepcopy(value)


def clean_singleton(value):
    """Create a fresh single-item sequence for dynamic parameters."""
    node = CommentedSeq()
    node.append(clean_yaml_node(value))
    return node


def load_inventory(path, problem, feature_set, label_mode, cost_mode):
    """Load inventory rows for one experiment combination."""
    rows = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (
                row.get("problem") == problem
                and row.get("feature_set") == feature_set
                and row.get("label_mode") == label_mode
                and row.get("cost_mode") == cost_mode
            ):
                rows.append(row)
    return rows


def row_by_family(rows):
    """Index inventory rows by model family."""
    indexed = {}
    for row in rows:
        family = row.get("model_family")
        if family in FAMILIES and family not in indexed:
            indexed[family] = row
    return indexed


def create_template_if_needed(source, template, refresh):
    """Create the canonical template from the technical YAML if needed."""
    source_path = Path(source)
    template_path = Path(template)
    if template_path.exists() and not refresh:
        print(f"Template already exists: {template_path}")
        return
    if not source_path.exists():
        raise SystemExit(f"Template source not found: {source_path}")
    template_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, template_path)
    print(f"Template written: {template_path}")


def find_template_model(template_data, family):
    """Find a representative model block in the template."""
    models = template_data.get("training", {}).get("models", [])
    for model in models:
        name = str(model.get("name", ""))
        cls = str(model.get("class", ""))
        if family == "RF" and ("RandomForest" in name or "RandomForest" in cls):
            return model
        if family == "LGBM" and ("LGBM" in name or "LGBM" in cls or "lightgbm" in cls):
            return model
        if family == "XGBoost" and ("XGB" in name or "XGB" in cls or "xgboost" in cls):
            return model
        if family == "LR" and ("LogisticRegression" in name or "LogisticRegression" in cls):
            return model
        if family == "LSEnsemble" and "LSEnsemble" in name:
            return model
    raise SystemExit(f"Template model not found for family: {family}")


def require_ruamel():
    """Return a configured ruamel YAML instance or stop with a clear message."""
    if YAML is None:
        raise SystemExit(
            "ruamel.yaml is required to preserve template comments. "
            "Install project requirements or run: pip install ruamel.yaml"
        )

    def represent_none(representer, data):
        """Render None explicitly as null, including inside sequences."""
        return representer.represent_scalar("tag:yaml.org,2002:null", "null")

    yaml_rt = YAML()
    yaml_rt.preserve_quotes = True
    yaml_rt.indent(mapping=2, sequence=4, offset=2)
    yaml_rt.width = 120
    yaml_rt.representer.add_representer(type(None), represent_none)
    return yaml_rt


def extract_best_config_from_comment(comment):
    """Extract key/value pairs from the best-configuration section of a comment."""
    params = {}
    in_section = False
    for raw_line in str(comment or "").splitlines():
        line = raw_line.strip()
        lower = line.lower()
        if not in_section and "mejor configuración" in lower:
            in_section = True
            continue
        if not in_section:
            continue
        if not line:
            if params:
                break
            continue
        if line.startswith("-") or re.match(r"^-+$", line):
            continue
        if any(marker in lower for marker in ("referencia", "resultado", "comentario", "comparación", "costes usados")):
            break
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)$", line)
        if match:
            params[match.group(1)] = parse_value(match.group(2))
    return params


def split_classic_params(config, template_model):
    """Split classic model config into params and dynamic_params."""
    template_params = set((template_model.get("params") or {}).keys())
    template_dynamic = set((template_model.get("dynamic_params") or {}).keys())
    params = copy.deepcopy(template_model.get("params") or {})
    dynamic = {}

    for key, value in config.items():
        if key in template_dynamic:
            dynamic[key] = singleton(value)
        elif key in template_params or key in CLASSIC_INFRA_PARAMS:
            params[key] = value
        else:
            dynamic[key] = singleton(value)

    for key, value in (template_model.get("dynamic_params") or {}).items():
        if key not in dynamic and key in config:
            dynamic[key] = singleton(config[key])
    return params, dynamic


def model_name(family, problem, feature_set, label_mode, cost_mode):
    """Build a generated model name."""
    prefix = FAMILY_NAME_PREFIX[family]
    feature = feature_set_for_filename(feature_set)
    suffix = "_coste_generated" if cost_mode == "asymmetric" else "_generated"
    return f"{prefix}_{problem}_{feature}_{label_mode}{suffix}"


def experiment_filename(problem, feature_set, label_mode, cost_mode):
    """Build the generated YAML filename."""
    feature = feature_set_for_filename(feature_set)
    suffix = "_coste" if cost_mode == "asymmetric" else ""
    return f"config_{problem}_{feature}_{label_mode}{suffix}.yaml"


def set_global_metadata(data, problem, feature_set, label_mode, cost_mode):
    """Update global YAML metadata for the generated experiment."""
    data.setdefault("data", {})["labels"] = [problem]
    preprocessing = data.setdefault("preprocessing", {})
    uniform = preprocessing.setdefault("uniform", {})
    feature_selection = preprocessing.setdefault("feature_selection", {})
    contextual = preprocessing.setdefault("contextual", {})
    normalized = normalize_feature_set(feature_set)

    feature_selection["alarm_features"] = "A" in normalized
    feature_selection["context_features"] = "C" in normalized
    contextual["enabled"] = "C" in normalized
    uniform["enabled"] = label_mode == "std"

    training = data.setdefault("training", {})
    costs = CommentedMap()
    costs["escalada"] = CommentedMap({"neg": 1, "pos": 1})
    costs["reportado"] = CommentedMap({"neg": 1, "pos": 1})
    if cost_mode == "symmetric":
        costs[problem] = CommentedMap({"neg": 1, "pos": 1})
    elif problem == "escalada":
        costs["escalada"] = CommentedMap({"neg": 1, "pos": 3})
    elif problem == "reportado":
        costs["reportado"] = CommentedMap({"neg": 2, "pos": 1})
    training["cost"] = costs


def class_cost_for(problem, cost_mode):
    """Return class_cost derived from problem costs."""
    if cost_mode == "symmetric":
        return [1.0, 1.0]
    if problem == "escalada":
        return [1.0, 3.0]
    return [2.0, 1.0]


def build_classic_model(row, template_model, family, problem, feature_set, label_mode, cost_mode):
    """Build a classic model block from inventory and template defaults."""
    config = extract_best_config_from_comment(row.get("comment_block", ""))
    params, dynamic = split_classic_params(config, template_model)
    return {
        "name": model_name(family, problem, feature_set, label_mode, cost_mode),
        "enabled": True,
        "class": template_model.get("class"),
        "params": params,
        "dynamic_params": dynamic,
    }


def csv_prefixed(row, prefix):
    """Extract non-empty CSV columns with a prefix."""
    result = {}
    for key, value in row.items():
        if key.startswith(prefix) and not is_empty(value):
            result[key[len(prefix):]] = parse_value(value)
    return result


def nested_from_flat(flat):
    """Build a nested mapping from underscore-separated flat keys."""
    nested = {}
    for key, value in flat.items():
        if key.startswith("warm_start_"):
            nested.setdefault("warm_start", {})[key[len("warm_start_"):]] = value
        elif key.startswith("model_configs_"):
            remainder = key[len("model_configs_"):]
            parts = remainder.split("_")
            if len(parts) >= 2:
                model_type = parts[0]
                param = "_".join(parts[1:])
                nested.setdefault("model_configs", {}).setdefault(model_type, {})[param] = value
            else:
                nested[key] = value
        else:
            nested[key] = value
    return nested


def update_active_base_config(params, row, base_learner):
    """Update params.base_learner_configs for the active base learner."""
    configs = params.setdefault("base_learner_configs", {})
    active = configs.setdefault(base_learner, {})

    generic = nested_from_flat(csv_prefixed(row, "baselearner_config_"))
    if generic:
        active.update(generic)

    if base_learner == "AMLP":
        for key, value in csv_prefixed(row, "amlp_").items():
            if key.startswith("warm_start_"):
                continue
            active[key] = value
        warm = csv_prefixed(row, "amlp_warm_start_")
        if warm:
            active["warm_start"] = warm
    elif base_learner == "CalibratedBooster":
        if not is_empty(row.get("baselearner_model_type")):
            active["model_type"] = parse_value(row.get("baselearner_model_type"))
        if not is_empty(row.get("baselearner_task")):
            active["task"] = parse_value(row.get("baselearner_task"))
        if not is_empty(row.get("baselearner_output_act")):
            active["output_act"] = parse_value(row.get("baselearner_output_act"))
        model_type = active.get("model_type") or row.get("lse_base_model")
        inner = csv_prefixed(row, "calibrated_inner_")
        inner.pop("model_name", None)
        if model_type and not inner:
            inner = csv_prefixed(row, f"baselearner_config_model_configs_{model_type}_")
        if model_type and inner:
            model_configs = active.setdefault("model_configs", {})
            model_configs[str(model_type)] = inner


def build_lse_model(row, template_model, problem, feature_set, label_mode, cost_mode):
    """Build an LSEnsemble model block from structured inventory columns."""
    params = copy.deepcopy(template_model.get("params") or {})
    dynamic = copy.deepcopy(template_model.get("dynamic_params") or {})
    base_learner = row.get("lse_base_learner") or row.get("base_learner")

    params["base_learner"] = base_learner
    params["class_cost"] = class_cost_for(problem, cost_mode)

    dynamic_map = {
        "alpha": "lse_alpha",
        "beta": "lse_beta",
        "Q_C": "lse_QC",
        "Q_RB_S": "lse_Q_RB_S",
        "Q_RB_C": "lse_Q_RB_C",
        "num_experts": "lse_num_experts",
    }
    for target, column in dynamic_map.items():
        if not is_empty(row.get(column)):
            dynamic[target] = singleton(parse_value(row.get(column)))

    update_active_base_config(params, row, base_learner)
    return {
        "name": model_name("LSEnsemble", problem, feature_set, label_mode, cost_mode),
        "enabled": True,
        "class": template_model.get("class"),
        "params": params,
        "dynamic_params": dynamic,
    }


def deep_update(target, updates):
    """Recursively update a ruamel/Python mapping without replacing whole sections."""
    for key, value in updates.items():
        if isinstance(value, dict):
            existing = target.setdefault(key, {})
            if isinstance(existing, dict):
                deep_update(existing, value)
            else:
                target[key] = copy.deepcopy(value)
        else:
            target[key] = copy.deepcopy(value)


def build_clean_dynamic_map(dynamic):
    """Build a clean dynamic_params mapping with fresh one-value sequences."""
    node = CommentedMap()
    for key, value in dynamic.items():
        if isinstance(value, list) and len(value) == 1:
            node[key] = clean_singleton(value[0])
        else:
            node[key] = clean_yaml_node(value)
    return node


def build_lse_dynamic_map(dynamic):
    """Build LSEnsemble dynamic_params with stable comments."""
    return build_clean_dynamic_map(dynamic)


def update_classic_model_block_in_place(model, generated_model):
    """Update one classic model block using clean params and dynamic_params."""
    model["name"] = generated_model["name"]
    model["enabled"] = generated_model.get("enabled", True)
    model["class"] = generated_model.get("class")
    model["params"] = clean_yaml_node(generated_model.get("params") or {})
    model["dynamic_params"] = build_clean_dynamic_map(generated_model.get("dynamic_params") or {})


def update_lse_model_block_in_place(model, generated_model):
    """Update LSEnsemble while preserving its documented template structure."""
    model["name"] = generated_model["name"]
    model["enabled"] = generated_model.get("enabled", True)
    model["class"] = generated_model.get("class")

    generated_params = generated_model.get("params") or {}
    params = model.setdefault("params", CommentedMap())
    params["base_learner"] = generated_params.get("base_learner")
    params["class_cost"] = clean_yaml_node(generated_params.get("class_cost"))
    if "input_size" in params:
        del params["input_size"]

    base_learner = generated_params.get("base_learner")
    generated_configs = generated_params.get("base_learner_configs") or {}
    configs = params.setdefault("base_learner_configs", CommentedMap())
    if base_learner and base_learner in generated_configs:
        generated_active = generated_configs.get(base_learner) or {}
        active = configs.setdefault(base_learner, CommentedMap())
        if base_learner == "CalibratedBooster":
            for key in ("model_type", "task", "output_act"):
                if key in generated_active:
                    active[key] = clean_yaml_node(generated_active[key])
            model_type = str(generated_active.get("model_type") or "")
            model_configs = active.setdefault("model_configs", CommentedMap())
            inner = (generated_active.get("model_configs") or {}).get(model_type)
            if model_type and inner:
                model_configs[model_type] = clean_yaml_node(inner)
        else:
            configs[base_learner] = clean_yaml_node(generated_active)

    model["dynamic_params"] = build_lse_dynamic_map(generated_model.get("dynamic_params") or {})


def find_model_index(models, family):
    """Find a representative model index in the template model list."""
    for idx, model in enumerate(models):
        name = str(model.get("name", ""))
        cls = str(model.get("class", ""))
        if family == "RF" and ("RandomForest" in name or "RandomForest" in cls):
            return idx
        if family == "LGBM" and ("LGBM" in name or "LGBM" in cls or "lightgbm" in cls):
            return idx
        if family == "XGBoost" and ("XGB" in name or "XGB" in cls or "xgboost" in cls):
            return idx
        if family == "LR" and ("LogisticRegression" in name or "LogisticRegression" in cls):
            return idx
        if family == "LSEnsemble" and "LSEnsemble" in name:
            return idx
    raise SystemExit(f"Template model not found for family: {family}")


def update_models_in_place(generated, template_data, indexed, problem, feature_set, label_mode, cost_mode, inventory):
    """Update template model blocks in place and keep auxiliary models disabled."""
    models = generated.setdefault("training", {}).setdefault("models", [])
    comments = {}

    for model in models:
        model["enabled"] = False

    for family in FAMILIES:
        row = indexed.get(family)
        if not row:
            print(f"WARNING: no inventory row for family {family}")
            continue
        idx = find_model_index(models, family)
        template_model = find_template_model(template_data, family)
        if family == "LSEnsemble":
            generated_model = build_lse_model(row, template_model, problem, feature_set, label_mode, cost_mode)
            update_lse_model_block_in_place(models[idx], generated_model)
        else:
            generated_model = build_classic_model(row, template_model, family, problem, feature_set, label_mode, cost_mode)
            update_classic_model_block_in_place(models[idx], generated_model)
        comments[generated_model["name"]] = model_comment(
            row, family, problem, feature_set, label_mode, cost_mode, inventory
        )

    return comments


def lse_comment_details(row):
    """Build extractor-friendly LSEnsemble configuration comments."""
    lines = [
        "  #",
        "  # Mejor configuración observada:",
        f"  # base_learner: {row.get('lse_base_learner') or row.get('base_learner', '')}",
    ]
    for key, column in [
        ("input_size", "lse_input_size"),
        ("alpha", "lse_alpha"),
        ("beta", "lse_beta"),
        ("QC", "lse_QC"),
        ("Q_RB_S", "lse_Q_RB_S"),
        ("Q_RB_C", "lse_Q_RB_C"),
        ("num_experts", "lse_num_experts"),
        ("class_cost", "problem_class_cost"),
    ]:
        if not is_empty(row.get(column)):
            lines.append(f"  # {key}: {row.get(column)}")

    base_learner = row.get("lse_base_learner") or row.get("base_learner", "")
    if base_learner == "CalibratedBooster":
        model_type = row.get("baselearner_model_type") or row.get("lse_base_model", "")
        lines.extend([
            "  #",
            "  # Base learner CalibratedBooster:",
            f"  # model_type: {model_type}",
        ])
        if not is_empty(row.get("baselearner_task")):
            lines.append(f"  # task: {row.get('baselearner_task')}")
        if not is_empty(row.get("baselearner_output_act")):
            lines.append(f"  # output_act: {row.get('baselearner_output_act')}")

        inner = csv_prefixed(row, "calibrated_inner_")
        inner.pop("model_name", None)
        if model_type and not inner:
            inner = csv_prefixed(row, f"baselearner_config_model_configs_{model_type}_")
        if inner:
            label = {
                "lgbm": "LightGBM",
                "xgb": "XGBoost",
                "rf": "RandomForest",
                "logreg": "LogReg",
            }.get(str(model_type), str(model_type))
            lines.extend(["  #", f"  # Base {label}:"])
            for key, value in inner.items():
                lines.append(f"  # {key}: {value}")
    return lines


def model_comment(row, family, problem, feature_set, label_mode, cost_mode, inventory):
    """Build a short model comment from inventory metrics."""
    family_label = {
        "RF": "Random Forest",
        "LGBM": "LightGBM",
        "XGBoost": "XGBoost",
        "LR": "Logistic Regression",
        "LSEnsemble": "LSEnsemble",
    }[family]
    selection = "BayesBenefit" if cost_mode == "asymmetric" else "BA"
    lines = [
        "  # ------------------------------------------------------------------",
        f"  # {family_label} - {problem.capitalize()} / {feature_set} / {label_mode} / {cost_mode}",
        f"  # Source inventory: {inventory}",
        f"  # Source YAML: {row.get('source_yaml', '')}",
        f"  # BA={row.get('BA', '')}, pD={row.get('pD', '')}, pFA={row.get('pFA', '')}",
    ]
    if row.get("BayesBenefit"):
        lines.append(f"  # BayesBenefit={row.get('BayesBenefit')}")
    lines.extend([
        "  # Note:",
        "  # Only explicitly documented optimized parameters are listed.",
        "  # Parameters not shown are inherited from the canonical template",
        "  # or from the estimator defaults.",
    ])
    if family == "LSEnsemble":
        lines.extend(lse_comment_details(row))
    lines.extend([
        f"  # Selection metric: {selection}",
        "  # ------------------------------------------------------------------",
    ])
    return "\n".join(lines)


def reindent_comment(comment, indent):
    """Move a generated model comment to the list indentation used by ruamel."""
    lines = []
    for line in comment.splitlines():
        if line.startswith("  #"):
            lines.append(indent + line[2:])
        else:
            lines.append(indent + line.lstrip())
    return "\n".join(lines)


def collect_previous_comment_block(lines):
    """Remove and return the contiguous comment block before a model item."""
    block = []
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("#")):
        block.append(lines.pop())
    block.reverse()
    return [line for line in block if line.strip()]


def reindent_existing_comment(block, indent):
    """Reindent an existing template comment block at model-list level."""
    return "\n".join(indent + line.lstrip() for line in block)


def insert_model_comments(yaml_text, comments_by_name):
    """Insert comments immediately before generated model blocks."""
    lines = []
    for line in yaml_text.splitlines():
        match = re.match(r"^(\s*)- name: (.+)$", line)
        if match:
            indent = match.group(1)
            name = str(parse_value(match.group(2)))
            if name in comments_by_name:
                collect_previous_comment_block(lines)
                lines.append(reindent_comment(comments_by_name[name], indent))
            else:
                block = collect_previous_comment_block(lines)
                if block:
                    lines.append(reindent_existing_comment(block, indent))
        lines.append(line)
    return "\n".join(lines) + "\n"


def normalize_lse_dynamic_comments(yaml_text):
    """Place LSEnsemble dynamic parameter comments in stable positions."""
    result = []
    in_lse = False
    in_dynamic = False
    skip_dynamic_comments = False
    inserted_alpha = False
    inserted_cost = False
    inserted_structure = False

    for line in yaml_text.splitlines():
        if re.match(r"^\s*- name: .*LSEnsemble_.*_generated", line):
            in_lse = True
            in_dynamic = False
        elif in_lse and re.match(r"^\s*- name: ", line):
            in_lse = False
            in_dynamic = False

        if in_lse and re.match(r"^      dynamic_params:\s*$", line):
            in_dynamic = True
            skip_dynamic_comments = True
            result.append(line)
            continue

        if in_dynamic:
            if re.match(r"^\s*$", line) or re.match(r"^\s*#", line):
                if skip_dynamic_comments:
                    continue
            if re.match(r"^        alpha:\s*", line) and not inserted_alpha:
                result.extend([
                    "        # Asymmetric switching parameters.",
                    "        #",
                    "        # alpha: majority -> minority switching factor.",
                    "        # beta : minority -> majority switching factor.",
                ])
                inserted_alpha = True
                skip_dynamic_comments = False
            elif re.match(r"^        Q_C:\s*", line) and not inserted_cost:
                result.extend([
                    "",
                    "        # Cost and rebalancing factors.",
                    "        #",
                    "        # Q_C    : Bayes decision cost ratio QC = (C10 - C00) / (C01 - C11).",
                    "        # Q_RB_S : neutral / population rebalancing factor.",
                    "        # Q_RB_C : classification-oriented rebalancing factor.",
                ])
                inserted_cost = True
                skip_dynamic_comments = False
            elif re.match(r"^        num_experts:\s*", line) and not inserted_structure:
                result.extend([
                    "",
                    "        # Ensemble structure.",
                ])
                inserted_structure = True
                skip_dynamic_comments = False
            elif re.match(r"^ {0,6}\S", line) and not re.match(r"^        ", line):
                in_dynamic = False

        result.append(line)

    return "\n".join(result) + "\n"


def normalize_calibrated_model_config_comments(yaml_text):
    """Ensure CalibratedBooster inner-model separators stay before their keys."""
    result = []
    headers = {
        "xgb": [
            "                # ----------------------------------------------------------",
            "                # XGBoost configuration",
            "                # ----------------------------------------------------------",
        ],
        "rf": [
            "                # ----------------------------------------------------------",
            "                # Random Forest configuration",
            "                # ----------------------------------------------------------",
        ],
        "logreg": [
            "                # ----------------------------------------------------------",
            "                # Logistic Regression configuration inside CalibratedBooster",
            "                # ----------------------------------------------------------",
        ],
    }

    for line in yaml_text.splitlines():
        key_match = re.match(r"^              (xgb|rf|logreg):\s*$", line)
        if key_match:
            key = key_match.group(1)
            recent = "\n".join(result[-4:])
            if key == "xgb" and "XGBoost configuration" not in recent:
                result.extend(headers[key])
            elif key == "rf" and "Random Forest configuration" not in recent:
                result.extend(headers[key])
            elif key == "logreg" and "Logistic Regression configuration" not in recent:
                result.extend(headers[key])
        result.append(line)

    return "\n".join(result) + "\n"


def normalize_lse_general_comments(yaml_text):
    """Align top-level LSEnsemble comments with params instead of nesting them."""
    result = []
    in_lse_header = False

    for line in yaml_text.splitlines():
        if re.match(r"^\s*- name: .*LSEnsemble_.*_generated", line):
            in_lse_header = True
        elif in_lse_header and re.match(r"^      params:\s*$", line):
            in_lse_header = False
        elif in_lse_header and re.match(r"^\s*- name: ", line):
            in_lse_header = False

        if in_lse_header and re.match(r"^        #", line):
            result.append("      " + line.lstrip())
        else:
            result.append(line)

    return "\n".join(result) + "\n"


parser = argparse.ArgumentParser(
    description="Generate SOCTRA training YAML from best-config inventory."
)
parser.add_argument("--inventory", default="docs/best_configurations_inventory.csv")
parser.add_argument("--template", default=TEMPLATE_DEFAULT)
parser.add_argument("--template-source", default=TEMPLATE_SOURCE_DEFAULT)
parser.add_argument("--problem", choices=["escalada", "reportado"])
parser.add_argument("--feature-set")
parser.add_argument("--label-mode", choices=["orig", "std"])
parser.add_argument("--cost-mode", choices=["symmetric", "asymmetric"])
parser.add_argument("--output-dir", default=OUTPUT_DIR_DEFAULT)
parser.add_argument("--refresh-template", action="store_true")
parser.add_argument("--create-template-only", action="store_true")
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()

create_template_if_needed(args.template_source, args.template, args.refresh_template)
if args.create_template_only:
    raise SystemExit(0)

missing = [
    name for name in ("problem", "feature_set", "label_mode", "cost_mode")
    if getattr(args, name) is None
]
if missing:
    raise SystemExit("Missing required arguments: " + ", ".join("--" + item.replace("_", "-") for item in missing))

feature_set = normalize_feature_set(args.feature_set)
yaml_rt = require_ruamel()
with Path(args.template).open("r", encoding="utf-8") as handle:
    template_data = yaml.safe_load(handle)
with Path(args.template).open("r", encoding="utf-8") as handle:
    generated = yaml_rt.load(handle)

rows = load_inventory(args.inventory, args.problem, feature_set, args.label_mode, args.cost_mode)
indexed = row_by_family(rows)
if not indexed:
    raise SystemExit("No inventory rows found for requested combination.")

set_global_metadata(generated, args.problem, feature_set, args.label_mode, args.cost_mode)
comments = update_models_in_place(
    generated,
    template_data,
    indexed,
    args.problem,
    feature_set,
    args.label_mode,
    args.cost_mode,
    args.inventory,
)
output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / experiment_filename(args.problem, feature_set, args.label_mode, args.cost_mode)
if output_path.exists() and not args.overwrite:
    raise SystemExit(f"Output already exists: {output_path}. Use --overwrite to replace it.")

stream = io.StringIO()
yaml_rt.dump(generated, stream)
yaml_text = stream.getvalue()
yaml_text = insert_model_comments(yaml_text, comments)
yaml_text = normalize_lse_dynamic_comments(yaml_text)
yaml_text = normalize_calibrated_model_config_comments(yaml_text)
yaml_text = normalize_lse_general_comments(yaml_text)
output_path.write_text(yaml_text, encoding="utf-8")
print(f"Generated YAML: {output_path}")
