"""Render a local, read-only archive search report. No optimizer requests."""

from pathlib import Path
import json, html, sys, time
from collections import Counter


def read(f, default=None):
    return json.loads(f.read_text()) if f.exists() else default


def verified_scores(folder, ids, selection):
    if not (folder / "test.json").is_file():
        return None
    t = read(folder / "test.json")
    frozen = read(folder / "frozen.json")
    if (
        frozen["candidate"] != selection["candidate"]
        or frozen["id"] != selection["id"]
        or t["version"] != "cf-" + frozen["id"] + "-test"
    ):
        raise ValueError("Freeze mismatch: " + str(folder))
    vals = {}
    for f in (folder / "evals/test-frozen").glob("**/run_*/results/*.json"):
        x = read(f)
        k = x["datapoint_name"], int(f.parents[1].name[4:])
        if k in vals or x["score"] not in (0, 1):
            raise ValueError("Invalid evaluator output")
        vals[k] = int(x["score"])
    if len(set(ids)) != len(ids) or set(vals) != {
        (n, i) for n in ids for i in range(1, 6)
    }:
        raise ValueError("Test coverage mismatch")
    if [sum(vals[n, i] for n in ids) for i in range(1, 6)] != t["correct"]:
        raise ValueError("Repeat totals disagree")
    return [sum(vals[n, i] for i in range(1, 6)) for n in ids]


def paired_table(paired, names):
    import csv, io, base64
    import numpy as np

    export = io.StringIO()
    writer = csv.writer(export)
    writer.writerow(
        [
            "benchmark",
            "rep",
            "solver_positions_per_method",
            "ours_correct",
            "reapo_correct",
            "total",
            "delta_pp",
            "low95",
            "high95",
            "question_wins",
            "ties",
            "losses",
        ]
    )
    rows = []
    for b, name in names.items():
        completed = []
        for i in range(1, 4):
            d = paired / b / f"rep{i}"
            stage = read(d / "status.json", {}).get("stage", "queued")
            budget = read(d / "budget.json", {})
            values = ["—", "—"]
            count = budget.get("positions_each", "—")
            interval = "—"
            selections = read(d / "selections.json")
            if selections:
                ids = [
                    x["name"]
                    for x in read(paired / "protocol" / (b + ".json"))["splits"]["test"]
                ]
                scores = [
                    verified_scores(d / m, ids, selections[m])
                    for m in ("ours", "reapo")
                ]
                values = [f"{20*sum(a)/len(ids):.2f}%" if a else "—" for a in scores]
                if all(scores) and stage == "verified":
                    z = (np.array(scores[0]) - np.array(scores[1])) * 20
                    low, high = np.percentile(
                        np.random.default_rng(20261216)
                        .choice(z, (10000, len(ids)))
                        .mean(1),
                        [2.5, 97.5],
                    )
                    interval = f"{z.mean():+.2f} [{low:.2f}, {high:.2f}]"
                    completed.append(z)
                    writer.writerow(
                        [
                            b,
                            i,
                            count,
                            sum(scores[0]),
                            sum(scores[1]),
                            5 * len(ids),
                            round(z.mean(), 3),
                            round(low, 3),
                            round(high, 3),
                            sum(z > 0),
                            sum(z == 0),
                            sum(z < 0),
                        ]
                    )
            else:
                runs = len(
                    list(
                        d.glob(
                            "search/gym/tmp_react_optimizer_*/round_*/round_stats.json"
                        )
                    )
                )
                if runs:
                    stage += f" · R{runs-1}"
            rows.append([name, i, stage, count, *values, interval])
        if len(completed) == 3:
            deltas = np.array(completed).mean(1)
            rows.append(
                [
                    name,
                    "全部",
                    "配对差值均值 ± 搜索间标准差",
                    "—",
                    "—",
                    "—",
                    f"{deltas.mean():+.2f} ± {deltas.std(ddof=1):.2f}",
                ]
            )
    link = base64.b64encode(export.getvalue().encode("utf-8-sig")).decode()
    return (
        '<section><h2>同预算实验 · V1 与 ReAPO</h2><p>双方均从官方初版出发，按实际训练题次配对。每道题先合并五次结果，再按题配对抽样 10,000 次。区间只反映本次题目抽样波动。三次配对全部核验后汇总搜索间标准差。空白表示尚未完成。</p><a href="data:text/csv;base64,'
        + link
        + '" download="matched.csv">导出已核验的配对 CSV</a><div style="overflow:auto"><table style="white-space:nowrap"><tr><th>任务</th><th>重复</th><th>阶段</th><th>各自训练题次</th><th>V1</th><th>ReAPO</th><th>差值及 95% 区间（百分点）</th></tr>'
        + "".join(
            "<tr>"
            + "".join("<td>" + html.escape(str(x)) + "</td>" for x in row)
            + "</tr>"
            for row in rows
        )
        + "</table></div></section>"
    )


def render(root):
    names = {"hotpotqa": "HotpotQA", "hover": "HoVer", "aime_2025_agent": "AIME-2025"}
    esc = lambda s: html.escape(str(s))

    def pre(x):
        return "<pre>" + esc(json.dumps(x, ensure_ascii=False, indent=2)) + "</pre>"

    def details(label, x):
        return "<details><summary>" + esc(label) + "</summary>" + x + "</details>"

    s = (
        """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>CodeFree · V4</title><style>body{max-width:1100px;margin:32px auto;padding:0 4%;background:#f6f6ef;color:#173b37;font:16px/1.62 system-ui}section{background:white;padding:18px;margin:18px 0;border:1px solid #d2e2de;border-radius:12px}h1,h2{margin:3px 0}summary,b{color:#00675c}summary{cursor:pointer;padding:7px}pre{background:#f6f7f6;white-space:pre-wrap;overflow-wrap:anywhere;padding:13px;max-height:480px;overflow:auto;font:14px/1.5 monospace}progress{accent-color:#177769;width:100%}small{color:#637371}td,th{padding:7px 10px;text-align:left;border-bottom:1px solid #dfe8e7}table{width:100%;border-collapse:collapse}</style><small>CODEFREE　 /　 V4　 /　 服务器快照　"""
        + time.strftime("%F %T")
        + """</small><h1>三榜进化与同预算对照</h1><p>V4 从官方初版出发。每轮探索三种修改，第二轮起再做一次模块交换或复测。只按验证集冻结一次，测试结果核验前留空。展开各轮可查看三份技能的真实输出。</p>"""
    )
    for b, name in names.items():
        d = root / "cells" / b
        st = read(d / "status.json", {})
        label = st.get("label", "queued")
        fail = read(d / "failure.json")
        if fail and (d / "failure.json").stat().st_mtime > st.get("at", 0):
            label = "failed"
        scores = []
        spend = Counter()
        for f in sorted(d.glob("requests/*json"), key=lambda p: p.stat().st_mtime):
            req = read(f)
            out = d / "evals" / f.stem
            v = read(out / "audited.json")
            total = len(req["names"]) * req["repeats"]
            finished = (
                total if v else sum(1 for _ in out.glob("**/run_*/results/*json"))
            )
            spend[f.stem.split("-")[0]] += finished
            if f.stem.startswith("train-") and v:
                scores.append((f.stem, v["correct"][0], total))
        test = read(d / "test.json")
        frozen = read(d / "frozen.json")
        n = 45 if b == "aime_2025_agent" else 150
        s += f'<section><h2>{name}</h2><b>{esc(label)}</b><p>训练 {spend["train"]} / {20*n}　验证 {spend["val"]+spend["confirm"]}　测试 {spend["test"]} / {150 if n==45 else 1500}</p><progress max="{20*n}" value="{spend["train"]}"></progress>'
        # Repeated evaluations of the same policy must be pooled, even when
        # the log labels refer to different proposal slots.
        pool = {}
        for key, numerator, denominator in scores:
            version = read(d / "requests" / (key + ".json"))["version"]
            pool.setdefault(version, []).append(numerator)
        if pool:
            ranked = sorted(pool, key=lambda v: -sum(pool[v]) / len(pool[v]))

            def line(v):
                vals = pool[v]
                return f"<tr><td>{esc(v)}</td><td>{' / '.join(map(str,vals))}</td><td>{100*sum(vals)/(n*len(vals)):.2f}%</td></tr>"

            s += details(
                "训练领先版 · " + ranked[0] + " · 同版重复取均值",
                "<table><tr><th>版本</th><th>各次答对数</th><th>训练均值</th></tr>"
                + "".join(map(line, ranked))
                + "</table>",
            )
        if label == "failed":
            s += pre(fail)
        if test:
            s += f'<h3>测试 {sum(test["correct"])*20/test["n"]:.2f}%　{test["correct"]}</h3>'
        if frozen:
            s += details("冻结指令 · " + frozen["id"], pre(frozen))
        s += details(
            "训练曲线 · 逐次答对数",
            "<table>"
            + "".join(
                f'<tr><td>{esc(k)}</td><td>{a}/{z}</td><td><progress value="{a}" max="{z}"></progress></td></tr>'
                for k, a, z in scores
            )
            + "</table>",
        )
        for rd in sorted(d.glob("rounds/r*")):
            dec = read(rd / "decision.json", {})
            body = pre(dec)
            for role in ["monitor", "attribute", "revise"]:
                f = rd / role / "result.json"
                if f.exists():
                    body += details(role, pre(read(f)))
            s += details(
                rd.name
                + "　父版 "
                + dec.get("parent", "…")
                + "　互补版本 "
                + str(dec.get("donor") or "—")
                + "　保留 "
                + dec.get("leader", "评测中"),
                body,
            )
        s += "</section>"
    paired = root.parent.parent / "matched-1216" / "run"
    if (paired / "design.json").exists():
        s += paired_table(paired, names)
    return s


if __name__ == "__main__":
    print(render(Path(sys.argv[1])))
