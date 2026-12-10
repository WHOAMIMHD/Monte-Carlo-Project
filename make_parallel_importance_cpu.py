from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r}.")
    return source.replace(old, new, 1)


def main():
    directory = Path(__file__).resolve().parent
    original = directory / "parallel_importance.py"
    destination = directory / "parallel_importance_cpu.py"
    source = original.read_text(encoding="utf-8-sig")

    # Count worker initialization once, in the first chunk it returns.
    source = replace_once(
        source,
        "def initialize_worker(settings):\n",
        "def initialize_worker(settings):\n"
        "    global _worker_cpu_baseline\n"
        "    _worker_cpu_baseline = time.process_time()\n",
    )
    source = replace_once(
        source,
        "def simulate_chunk(bounds):\n",
        "def simulate_chunk(bounds):\n"
        "    global _worker_cpu_baseline\n"
        "    cpu_start = _worker_cpu_baseline\n"
        "    _worker_cpu_baseline = time.process_time()\n"
        "    if cpu_start is None:\n"
        "        cpu_start = _worker_cpu_baseline\n"
        "    _worker_cpu_baseline = None\n",
    )
    source = replace_once(
        source,
        "    return rows\n",
        "    return rows, time.process_time() - cpu_start\n",
    )
    source = replace_once(
        source,
        'f"_n{args.n}_seed{args.seed}_W{args.workers}"',
        'f"_n{args.n}_seed{args.seed}_W{args.workers}_cpu"',
    )
    source = replace_once(
        source,
        "    start = time.perf_counter()\n",
        "    start = time.perf_counter()\n"
        "    parent_cpu_start = time.process_time()\n"
        "    worker_cpu_seconds = 0.0\n",
    )
    source = replace_once(
        source,
        "            for rows in executor.map(simulate_chunk, bounds, chunksize=1):\n",
        "            for rows, chunk_cpu in executor.map(\n"
        "                simulate_chunk, bounds, chunksize=1\n"
        "            ):\n"
        "                worker_cpu_seconds += chunk_cpu\n",
    )
    source = replace_once(
        source,
        "    elapsed = time.perf_counter() - start\n",
        "    elapsed = time.perf_counter() - start\n"
        "    parent_cpu_seconds = time.process_time() - parent_cpu_start\n"
        "    cpu_seconds = parent_cpu_seconds + worker_cpu_seconds\n",
    )
    source = replace_once(
        source,
        '        f"Wall time, including worker startup and output: {elapsed:.3f} s",\n',
        '        f"Wall time, including worker startup and output: {elapsed:.3f} s",\n'
        '        f"Parent batch CPU time: {parent_cpu_seconds:.3f} CPU-s",\n'
        '        f"Worker CPU time (initialization and chunks): {worker_cpu_seconds:.3f} CPU-s",\n'
        '        f"Total measured CPU time: {cpu_seconds:.3f} CPU-s",\n'
        '        "Worker timing excludes startup, imports and result transfer.",\n'
        '        "CPU efficiency = 1 / (SE^2 * measured CPU seconds).",\n',
    )
    source = replace_once(
        source,
        '            lines.append(f"  Figure of merit: {fom:.8g}")\n',
        '            lines.append(f"  Figure of merit: {fom:.8g}")\n'
        '            se = abs(tally.mean) * rse\n'
        '            if se > 0 and cpu_seconds > 0:\n'
        '                efficiency = 1.0 / (se**2 * cpu_seconds)\n'
        '                lines.append(f"  CPU efficiency: {efficiency:.8g}")\n'
        '            else:\n'
        '                lines.append("  CPU efficiency: undetermined")\n',
    )
    source = replace_once(
        source,
        '            lines.append("  Figure of merit: undetermined")\n',
        '            lines.append("  Figure of merit: undetermined")\n'
        '            lines.append("  CPU efficiency: undetermined")\n',
    )
    source = replace_once(
        source,
        '            "wall_seconds": elapsed,\n',
        '            "wall_seconds": elapsed,\n'
        '            "parent_cpu_seconds": parent_cpu_seconds,\n'
        '            "worker_cpu_seconds": worker_cpu_seconds,\n'
        '            "measured_cpu_seconds": cpu_seconds,\n',
    )

    compile(source, str(destination), "exec")
    with destination.open("x", encoding="utf-8") as file:
        file.write(source)
    print(f"Created {destination}")


if __name__ == "__main__":
    main()