"""Create resource-ready SOCTRA YAML copies without touching originals."""

import argparse
import re
from pathlib import Path


CANONICAL_RE = re.compile(
    r"^config_(escalada|reportado)_(A_C|A|C)_(orig|std)(_(coste|costes|AMLP))?\.yaml$"
)

RESOURCE_BLOCK = [
    "  resources:\n",
    "    device: cpu\n",
    "    allow_mps: false\n",
    "    torch_num_threads: auto\n",
    "    omp_num_threads: 1\n",
    "    mkl_num_threads: 1\n",
    "    openblas_num_threads: 1\n",
    "    numexpr_num_threads: 1\n",
    "    sklearn_n_jobs: null\n",
    "    tree_n_jobs: null\n",
    "    set_environment_threads: true\n",
    "    log_cuda_memory: false\n",
    "\n",
]

EXECUTION_BLOCK = [
    "  execution:\n",
    "    mode: sequential\n",
    "    parallelize_configs: false\n",
    "    config_jobs: 1\n",
    "    parallelize_simus: false\n",
    "    sim_jobs: 1\n",
    "    backend: processes\n",
    "    force_final_refit_parallel: true\n",
    "\n",
]


def line_indent(line):
    return len(line) - len(line.lstrip(" "))


def find_training_bounds(lines):
    start = None
    for idx, line in enumerate(lines):
        if re.match(r"^training:\s*(#.*)?$", line):
            start = idx
            break
    if start is None:
        return None, None

    end = len(lines)
    for idx in range(start + 1, len(lines)):
        line = lines[idx]
        if line.strip() and not line.startswith(" ") and not line.lstrip().startswith("#"):
            end = idx
            break
    return start, end


def block_end(lines, start, training_end):
    for idx in range(start + 1, training_end):
        line = lines[idx]
        if not line.strip():
            continue
        if line_indent(line) <= 2 and not line.lstrip().startswith("#"):
            return idx
    return training_end


def comment_prelude_start(lines, start, training_start):
    idx = start
    while idx > training_start + 1:
        prev = lines[idx - 1]
        stripped = prev.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("#"):
            idx -= 1
            continue
        if line_indent(prev) == 2 and prev.lstrip().startswith("#"):
            idx -= 1
            continue
        break
    return idx


def remove_child_block(lines, training_start, training_end, key):
    idx = training_start + 1
    removed = False
    while idx < training_end:
        if re.match(r"^  " + re.escape(key) + r":\s*(#.*)?$", lines[idx]):
            end = block_end(lines, idx, training_end)
            prelude = comment_prelude_start(lines, idx, training_start)
            del lines[prelude:end]
            training_end -= end - prelude
            idx = prelude
            removed = True
            continue
        idx += 1
    return training_end, removed


def replace_legacy_line(line, key, value):
    comment = ""
    if "#" in line:
        comment = "  " + line[line.index("#"):].rstrip()
    return f"  {key}: {value}{comment}\n"


def ensure_legacy_fields(lines, training_start, training_end):
    found_parallelize = None
    found_jobs = None
    anchor = training_start + 1

    for idx in range(training_start + 1, training_end):
        if re.match(r"^  parallelize_configs:\s*", lines[idx]):
            found_parallelize = idx
        elif re.match(r"^  parallel_jobs:\s*", lines[idx]):
            found_jobs = idx
        elif re.match(r"^  (n_simus|model_selection|final_refit):\s*", lines[idx]):
            anchor = idx + 1

    if found_parallelize is not None:
        lines[found_parallelize] = replace_legacy_line(
            lines[found_parallelize], "parallelize_configs", "false"
        )
    else:
        lines.insert(anchor, "  parallelize_configs: false     # Legacy compatibility flag. Prefer training.execution.mode for new runs.\n")
        training_end += 1
        anchor += 1

    if found_jobs is not None:
        lines[found_jobs] = replace_legacy_line(lines[found_jobs], "parallel_jobs", "1")
    else:
        insert_at = found_parallelize + 1 if found_parallelize is not None else anchor
        lines.insert(insert_at, "  parallel_jobs: 1               # Legacy compatibility value. Prefer training.execution.config_jobs for new runs.\n")
        training_end += 1

    return training_end


def find_insertion_point(lines, training_start, training_end):
    last_legacy = None
    fallback_keys = ("cost", "feature_mode", "models")

    for idx in range(training_start + 1, training_end):
        if re.match(r"^  (parallelize_configs|parallel_jobs):\s*", lines[idx]):
            last_legacy = idx

    if last_legacy is not None:
        return last_legacy + 1

    for key in fallback_keys:
        for idx in range(training_start + 1, training_end):
            if re.match(r"^  " + key + r":\s*", lines[idx]):
                return idx

    return training_start + 1


def normalize_text(text):
    lines = text.splitlines(True)
    training_start, training_end = find_training_bounds(lines)
    if training_start is None:
        return text, False

    training_end, _ = remove_child_block(lines, training_start, training_end, "resources")
    training_end, _ = remove_child_block(lines, training_start, training_end, "execution")
    training_end = ensure_legacy_fields(lines, training_start, training_end)

    insert_at = find_insertion_point(lines, training_start, training_end)
    new_block = ["\n"] + RESOURCE_BLOCK + EXECUTION_BLOCK
    lines[insert_at:insert_at] = new_block
    return "".join(lines), True


parser = argparse.ArgumentParser(
    description="Create normalized resource-ready copies of canonical SOCTRA YAML configs."
)
parser.add_argument("--input-dir", default="config")
parser.add_argument("--output-dir", default="config_resource_ready")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

input_dir = Path(args.input_dir)
output_dir = Path(args.output_dir)

processed = []
ignored = []
written = []
warnings = []

if not input_dir.exists():
    raise SystemExit(f"Input directory not found: {input_dir}")

if not args.dry_run:
    output_dir.mkdir(parents=True, exist_ok=True)

for path in sorted(input_dir.glob("*.yaml")):
    if not CANONICAL_RE.match(path.name):
        ignored.append(path.name)
        continue

    processed.append(path.name)
    original = path.read_text(encoding="utf-8")
    normalized, has_training = normalize_text(original)
    if not has_training:
        warnings.append(f"WARNING: training section not found in {path.name}")

    out_path = output_dir / path.name
    if not args.dry_run:
        out_path.write_text(normalized, encoding="utf-8")
        written.append(str(out_path))

print("YAMLs processed:")
for name in processed:
    print(f"  {name}")

print("YAMLs ignored:")
for name in ignored:
    print(f"  {name}")

print("YAMLs written:")
for name in written:
    print(f"  {name}")

for warning in warnings:
    print(warning)

print(f"Summary: processed={len(processed)} ignored={len(ignored)} written={len(written)}")
