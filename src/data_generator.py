
import numpy as np
import pandas as pd

def generate(n=800, seed=0):
    np.random.seed(seed)
    rows = []
    for _ in range(n):
        tasks = np.random.randint(2, 12)
        deps = np.random.randint(1, tasks)
        cpu = np.random.rand()*8
        mem = np.random.rand()*32
        ext = np.random.randint(0, 15)
        retry = np.random.randint(0,2)
        drift = np.random.rand()

        risk = 0.35*(tasks/12) + 0.25*(ext/15) + 0.25*(1-retry) + 0.15*drift
        label = 1 if risk > 0.5 else 0

        rows.append([tasks,deps,cpu,mem,ext,retry,drift,label])

    cols = ["tasks","deps","cpu","mem","ext_calls","retry","drift","label"]
    return pd.DataFrame(rows, columns=cols)
