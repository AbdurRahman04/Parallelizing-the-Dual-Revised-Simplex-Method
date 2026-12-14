"""Verify the reported HiGHS IPM cross check on the downloaded sgpf5y6 MPS."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import highspy
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mps", help="Path to the sgpf5y6 MPS file in the benchmark archive")
args = parser.parse_args()

solver = highspy.Highs()
solver.setOptionValue("output_flag", False)
solver.setOptionValue("solver", "ipm")
solver.setOptionValue("threads", 1)
source = Path(args.mps)
with tempfile.TemporaryDirectory() as directory:
    model = source
    if source.suffix.lower() != ".mps":
        model = Path(directory) / "sgpf5y6.mps"
        shutil.copyfile(source, model)
    if solver.readModel(str(model)) != highspy.HighsStatus.kOk:
        raise SystemExit("Could not read the benchmark model.")
if solver.run() != highspy.HighsStatus.kOk or solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
    raise SystemExit("HiGHS did not report an optimal solution.")
info = solver.getInfo()
lp = solver.getLp()
print(json.dumps({
    "model": "sgpf5y6",
    "highs_version": solver.version(),
    "status": "Optimal",
    "objective": info.objective_function_value,
    "objective_from_primal": float(np.dot(lp.col_cost_, solver.getSolution().col_value) + lp.offset_),
    "max_primal_infeasibility": info.max_primal_infeasibility,
    "max_dual_infeasibility": info.max_dual_infeasibility,
}, indent=2))
