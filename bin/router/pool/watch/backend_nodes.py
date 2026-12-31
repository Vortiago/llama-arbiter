"""The NUMA nodes a backend runs on, read from its process. The launch binds
the process to its NODE (bin/common.sh) and writes its pid to RUN/<name>.pid
(bin/run-lib.sh). A backend that runs on another machine has no pid file."""

from pathlib import Path
from ..machine import parse_cpulist

ALLOWED = "Cpus_allowed_list:"


def backend_nodes(pid_file, nodes, proc=Path("/proc")):
    """The ids of the nodes whose cpus the process may run on, in order, or
    None when the pid file, the process or the nodes cannot be read."""
    try:
        pid = int(Path(pid_file).read_text().strip())
        status = (Path(proc) / str(pid) / "status").read_text()
    except (OSError, ValueError):
        return None
    line = next((line for line in status.splitlines()
                 if line.startswith(ALLOWED)), None)
    if line is None:
        return None
    try:
        allowed = parse_cpulist(line[len(ALLOWED):])
    except ValueError:
        return None
    return [node["id"] for node in nodes if node["cpus"] & allowed] or None
