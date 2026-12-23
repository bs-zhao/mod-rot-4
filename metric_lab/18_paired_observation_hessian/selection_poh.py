"""Panel-wide confirmation selection after the screening lock."""
from common import read_csv, unseal
from metrics_adapter import FC, UU01, UU03


def shortlist(parent):
    unseal(parent)
    coverage = [r for r in read_csv(parent/"results/fixed_coverage.csv")
                if r["measure"] == "paired" and r["stage"] == "val_d"]
    if not coverage:
        raise ValueError("POH01 has no sealed paired VAL-D coverage")
    groups = ["all", "L"]
    result = []
    for group in groups:
        rs = [r for r in coverage if r["panel"] == group]
        result.append((rs[0]["metric"],rs[0]["frame"]))
    for r in coverage:
        if r["panel"]=="all" and r["metric"] in (UU01,UU03,FC):
            candidate = (r["metric"],r["frame"])
            if candidate not in result:
                result.append(candidate)
                break
    return list(dict.fromkeys(result))
