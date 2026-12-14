"""Correct the paper's event-date p-values and format them for reporting."""

import numpy as np
import pandas as pd

# Use the same feature families as feature construction and the window sweep.
from .its_features import FEATURE_GROUPS


def bonferroni_event_results(its_results):
    """Correct level/slope tests within each sample and feature family."""
    rows = []
    for family, features in FEATURE_GROUPS.items():
        for feature in features:
            for source, mapping in [("ua", its_results.get("ua", {})),
                ("de", its_results.get("de", {}))]:
                frame = mapping.get(feature)
                # German-only omissions and features with no eligible dates have no test.
                if frame is None or frame.empty:
                    continue
                event = frame.loc[frame["is_event"]]
                if event.empty:
                    continue
                row = event.iloc[0]
                # Intercept and pre-event slope are not in the paper's correction families.
                for beta in ["beta2", "beta3"]:
                    key = f"{beta}_p_value"
                    if key not in row:
                        raise ValueError("Raw p-values missing: rerun 3-ITS-analysis.ipynb.")
                    rows.append(dict(family=family, feature=feature, source=source,
                        coefficient=beta, estimate=row[beta], ci_low=row[f"{beta}_ci_low"],
                        ci_high=row[f"{beta}_ci_high"], p_value=row[key]))
    result = pd.DataFrame(rows, columns=["family", "feature", "source", "coefficient",
        "estimate", "ci_low", "ci_high", "p_value"])
    corrected = result["source"].isin(["ua", "de"])
    # Count both level and slope tests, separately within each sample/family.
    result["family_size"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result.loc[corrected, "family_size"] = result.loc[corrected].groupby(
        ["source", "family"])["coefficient"].transform("size")
    result["p_bonferroni"] = np.nan
    # Multiply by the number of tests and cap at one; a missing p-value stays missing.
    result.loc[corrected, "p_bonferroni"] = (
        result.loc[corrected, "p_value"] * result.loc[corrected, "family_size"]).astype(float).clip(upper=1)
    result["significant_bonferroni"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result.loc[corrected, "significant_bonferroni"] = result.loc[corrected, "p_bonferroni"] < .05
    result["inference"] = result.source.map({"ua": "primary; Bonferroni",
        "de": "secondary; Bonferroni"})
    # Confidence intervals remain the original pointwise 95% HAC intervals.
    result["p_reported"] = result["p_bonferroni"].where(corrected, result["p_value"])
    result["significant_reported"] = result["p_reported"] < .05
    return result
