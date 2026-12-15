"""Public experiment manifest. All counts refer to distinct questions."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "gpt-4.1-mini-2025-04-14"
RELEASE = "v1.0.0"
OPT = "gpt-6.1-terra"
OURS_TERRA = "codefree-terra"
REAPO_TERRA = "reapo-terra"
REAPO_TERRA_VAL = "reapo-terra-val"
BENCH = {
    "hotpotqa": (150, 300, 300),
    "hover": (150, 300, 300),
    "aime_2025_agent": (45, 45, 30),
}
RELEASES = [
    "baseline-test",
    "miprov2-nd-test",
    "miprov2-test",
    "gepa__gpt-4.1-mini-test",
    "gepa-merge__gpt-4.1-mini-test",
    "reapo__gpt-4.1-mini-test",
]


def methods(bench):
    return [
        v for v in RELEASES if not (bench == "aime_2025_agent" and v == RELEASES[4])
    ]


# ReAPO Table 1, percentages in RELEASES order.
PAPER = dict(
    hotpotqa=[39.3, 34.3, 62.7, 68.5, 67.1, 68.5],
    hover=[43.9, 47.1, 48.9, 52.3, 51.3, 54.3],
    aime_2025_agent=[46.7, 47.3, 44.7, 48.0, 48.0, 50.7],
)
