from pathlib import Path

import numpy as np
import pandas as pd

from paper_data import t3, t4

RESULTS = Path(__file__).resolve().parents[1] / "results"
CONFIGURATIONS = ["hsol", "pami1", "pami8", "sip8"]
runs = pd.read_csv(RESULTS / "hsol_runs.csv")
optimal = runs.loc[runs.status.eq("OPTIMAL")].copy()


def medians(column):
    values = optimal.loc[optimal[column].gt(0)]
    return (
        values.groupby(["model", "configuration"])[column].median()
        .unstack("configuration")
        .reindex(index=t4.index, columns=CONFIGURATIONS)
    )


arc = medians("hsol_time_s").add_prefix("a_")
pub = t4[["t_hsol", "t_pami1", "t_pami8", "t_sip8"]].copy()
pub.columns = ["p_" + configuration for configuration in CONFIGURATIONS]
D = pub.join(arc).join(t3[["rows", "cols", "nnz", "ftran_pct", "btran_pct", "hyper_sparse"]])


def gm(values):
    return float(np.exp(np.log(np.asarray(values, float)).mean()))
