"""Generate CPU-timed copies of the moderated-gold and iron drivers."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent

EFFICIENCY = '''
def cpu_efficiency(standard_error, cpu_seconds):
    if standard_error is None or cpu_seconds <= 0:
        return "undetermined"
    se = float(standard_error)
    if not 0 < se < float("inf"):
        return "undetermined"
    return f"{1.0 / (se**2 * cpu_seconds):.6e}"


'''


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one occurrence of {old!r}.")
    return source.replace(old, new, 1)


def apply(source, edits):
    for old, new in edits:
        source = replace_once(source, old, new)
    return source


def read(name):
    return (ROOT / name).read_text(encoding="utf-8-sig")


def gold_transport():
    return apply(read("splitting_transport.py"), [
        (
            "def run_batch(",
            EFFICIENCY + "def run_batch(",
        ),
        (
            'f"_R{radius_tag}_n{args.n}_seed{args.seed}"',
            'f"_R{radius_tag}_n{args.n}_seed{args.seed}_cpu"',
        ),
        (
            "    start = time.perf_counter()",
            "    cpu_start = time.process_time()\n"
            "    start = time.perf_counter()",
        ),
        (
            "    elapsed = time.perf_counter() - start",
            "    elapsed = time.perf_counter() - start\n"
            "    cpu_seconds = time.process_time() - cpu_start",
        ),
        (
            "        append_score_summary(lines, name, tally, 0.15)",
            "        append_score_summary(lines, name, tally, 0.15)\n"
            "        lines.append(\n"
            '            f"  CPU efficiency: '
            '{cpu_efficiency(tally.standard_error, cpu_seconds)}"\n'
            "        )",
        ),
        (
            '    summary = "\\n".join(lines) + "\\n"',
            "    lines.extend([\n"
            '        f"Measured batch CPU time: {cpu_seconds:.3f} CPU-s",\n'
            '        "CPU efficiency = 1 / (SE^2 * CPU seconds).",\n'
            '        "Batch CPU timing excludes setup before the history loop.",\n'
            "    ])\n"
            '    summary = "\\n".join(lines) + "\\n"',
        ),
    ])


def gold_driver():
    return replace_once(
        read("test_inner_splitting.py"),
        "from splitting_transport import",
        "from splitting_transport_cpu import",
    )


def iron_driver():
    return apply(read("iron_activation_profile_split.py"), [
        (
            "def run_configuration(",
            EFFICIENCY
            + '''def timed_initialize_worker(settings):
    global worker_init_cpu
    start = time.process_time()
    initialize_worker(settings)
    worker_init_cpu = time.process_time() - start


def timed_simulate_chunk(bounds):
    global worker_init_cpu
    start = time.process_time()
    rows = simulate_chunk(bounds)
    cpu = time.process_time() - start + worker_init_cpu
    worker_init_cpu = 0.0
    return rows, cpu


def run_configuration(''',
        ),
        (
            'f"_bins{args.bins}_n{args.n}_seed{args.seed}"',
            'f"_bins{args.bins}_n{args.n}_seed{args.seed}_cpu"',
        ),
        (
            "    started = time.perf_counter()",
            "    worker_cpu = 0.0\n"
            "    parent_cpu_start = time.process_time()\n"
            "    started = time.perf_counter()",
        ),
        (
            "initializer=initialize_worker,",
            "initializer=timed_initialize_worker,",
        ),
        (
            "            for batch in executor.map(simulate_chunk, chunks):",
            "            for batch, batch_cpu in executor.map(timed_simulate_chunk, chunks):\n"
            "                worker_cpu += batch_cpu",
        ),
        (
            "    wall_time = time.perf_counter() - started",
            "    wall_time = time.perf_counter() - started\n"
            "    parent_cpu = time.process_time() - parent_cpu_start\n"
            "    total_cpu = parent_cpu + worker_cpu",
        ),
        (
            '        f"Wall time: {wall_time:.3f} s",',
            '        f"Wall time: {wall_time:.3f} s",\n'
            '        f"Parent CPU time: {parent_cpu:.3f} CPU-s",\n'
            '        f"Worker CPU time: {worker_cpu:.3f} CPU-s",\n'
            '        f"Total measured CPU time: {total_cpu:.3f} CPU-s",\n'
            '        "CPU efficiency = 1 / (SE^2 * CPU seconds).",\n'
            '        "Worker timing includes initialization and history chunks.",\n'
            '        "Worker timing excludes startup, imports and result transfer.",',
        ),
        (
            '"RSE | Nonzero | Goal_met | FOM",',
            '"RSE | Nonzero | Goal_met | FOM | CPU efficiency",',
        ),
        (
            'f"{count} | {goal_met} | {format_value(fom)}"',
            'f"{count} | {goal_met} | {format_value(fom)} | "\n'
            '                f"{cpu_efficiency(se, total_cpu)}"',
        ),
        (
            '            f"Whole-door standard error: {format_value(total_se)}",',
            '            f"Whole-door standard error: {format_value(total_se)}",\n'
            '            f"Whole-door CPU efficiency: {cpu_efficiency(total_se, total_cpu)}",',
        ),
    ])


def main():
    outputs = {
        "splitting_transport_cpu.py": gold_transport(),
        "test_inner_splitting_cpu.py": gold_driver(),
        "iron_activation_profile_split_cpu.py": iron_driver(),
    }

    # Validate all copies before writing any file.
    for name, source in outputs.items():
        compile(source, str(ROOT / name), "exec")

    for name, source in outputs.items():
        path = ROOT / name
        if path.exists() and path.read_text(encoding="utf-8-sig") != source:
            raise FileExistsError(f"An existing copy differs: {path}")

    for name, source in outputs.items():
        path = ROOT / name
        if not path.exists():
            path.write_text(source, encoding="utf-8")
        print(f"Ready: {path}")


if __name__ == "__main__":
    main()