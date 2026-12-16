"""Render a local, read-only archive search report. No optimizer requests."""

from pathlib import Path
import json, html, sys, time
from collections import Counter


def read(f, default=None):
    return json.loads(f.read_text()) if f.exists() else default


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
        s += "<section><h2>独立对照 · V1 与 ReAPO</h2><p>两边从同一初版起步，按 ReAPO 实际完成轮数匹配预算。与上方 V4 分开报告。</p><table><tr><th>任务</th><th>重复</th><th>阶段</th><th>轮数</th><th>V1 / ReAPO 测试</th></tr>"
        for b, name in names.items():
            for i in range(1, 4):
                d = paired / b / f"rep{i}"
                stage = read(d / "status.json", {}).get("stage", "queued")
                n = read(d / "budget.json", {}).get("proposals")
                if n is None:
                    n = max(
                        0,
                        len(
                            list(
                                d.glob(
                                    "search/gym/tmp_react_optimizer_*/round_*/round_stats.json"
                                )
                            )
                        )
                        - 1,
                    )
                res = read(d / "results.json")
                pair = (
                    " / ".join(
                        f"{100*res[k]['correct']/res[k]['total']:.2f}%"
                        for k in ["ours", "reapo"]
                    )
                    if res
                    else "—"
                )
                s += f"<tr><td>{name}</td><td>{i}</td><td>{esc(stage)}</td><td>{n}</td><td>{pair}</td></tr>"
        s += "</table></section>"
    return s


if __name__ == "__main__":
    print(render(Path(sys.argv[1])))
