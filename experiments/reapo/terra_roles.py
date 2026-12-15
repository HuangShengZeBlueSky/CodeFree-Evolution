"""Three isolated instruction-driven roles. Only training evidence crosses this boundary."""

import json
import random
import re
import time

from gym_adapter import bind, load, save, trace_text, evidence
from study import HERE
from transport import ProviderOutage, retryable

OPT = "gpt-6.1-terra"
ROLES = ("monitor", "attribute", "revise")


def skills():
    return {
        name: (HERE / "skills" / "terra" / name / "SKILL.md").read_text()
        for name in ROLES
    }


def trim(x, n):
    text = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return (
        text if len(text) <= n else text[: n // 2] + " … [excerpt] … " + text[-n // 2 :]
    )


def card(row, scored):
    c = evidence(row, scored)
    if isinstance(c["expected"], dict) and "reasoning" in c["expected"]:
        c["expected"] = {
            k: (trim(v, 1200) if k == "reasoning" else v)
            for k, v in c["expected"].items()
        }
    actual = c["actual"] or {}
    if isinstance(actual, dict) and "retrieved_docs" in actual:
        docs = [s.split(" | ", 1)[0] for s in actual["retrieved_docs"]]
        c["actual"] = {"hop1": docs[:7], "hop2": docs[7:14], "hop3": docs[14:]}
    elif isinstance(actual, dict):
        c["actual"] = {
            k: trim(v, 2400)
            for k, v in actual.items()
            if k in ("reasoning", "answer", "type", "error_type")
        }
    spans = trace_text(scored[1])
    trace = []
    for s in json.loads(spans) if spans.startswith("[") else []:
        try:
            out = json.loads(s["output"])["generations"][0][0]["text"]
        except (KeyError, IndexError, TypeError, ValueError):
            out = s.get("output") or ""
        trace.append(trim(out, 1600))
    c["stage_outputs_in_order"] = trace
    return c


def panel(train, records, step, reference=None):
    # No validation or test records are accepted by this function.
    if set(records) != {(n, 1) for n in train}:
        raise ValueError("Training panel coverage mismatch")
    rng = random.Random(41 + step)
    selected = {}
    for score, limit in ((0, 12), (1, 6)):
        keys = sorted(n for n in train if records[n, 1][0] == score)
        rng.shuffle(keys)
        if reference:
            keys.sort(key=lambda n: reference[n, 1][0] == score)
        for k in keys[:limit]:
            selected[k] = card(train[k], records[k, 1])
    return selected


def validate(kind, x, p):
    if not isinstance(x, dict):
        raise ValueError("Expected a JSON object")
    mods = set(p["parent"])

    def subset(k, pool, minimum=1):
        a = x.get(k)
        if (
            not isinstance(a, list)
            or not all(isinstance(z, str) for z in a)
            or len(set(a)) != len(a)
            or len(a) < minimum
            or not set(a) <= set(pool)
        ):
            raise ValueError(
                "Check unique IDs in " + k + " against " + str(sorted(pool))
            )

    def nonempty(k):
        if not isinstance(x.get(k), str) or not x[k].strip():
            raise ValueError("Missing " + k)

    nonempty("reason")
    if kind == "monitor":
        for f, v, num in [("failures", 0, 3), ("controls", 1, 2)]:
            pool = [k for k, c in p["panel"].items() if c["score"] == v]
            subset(f, pool, min(num, len(pool)))
        subset("priority", mods)
    if kind == "attribute":
        subset("scope", mods)
        for k in ["mechanism", "alternative", "prediction", "falsifier"]:
            nonempty(k)
        subset("cases", p["monitor"]["failures"], min(2, len(p["monitor"]["failures"])))
        if p["round"] == 1 and set(x["scope"]) != mods:
            raise ValueError("Opening proposal must cover all active slots")
    if kind == "revise":
        nonempty("risk")
        edits = x.get("edits")
        if (
            not isinstance(edits, dict)
            or not edits
            or set(edits) != set(p["diagnosis"]["scope"])
        ):
            raise ValueError("Replace exactly the selected module names")
        for k, s in edits.items():
            if (
                not isinstance(s, str)
                or not 35 <= len(s.strip()) <= 5000
                or s.strip() == p["parent"][k].strip()
            ):
                raise ValueError(
                    "Supply a changed instruction of 35–5000 characters for " + k
                )
            if re.search(r"\b(?:aime-)?train-\d+", s, re.I):
                raise ValueError("Remove training identifiers")
            for c in p["panel"].values():
                if any(
                    len(str(v)) >= 30 and str(v).lower() in s.lower()
                    for v in c["inputs"].values()
                ):
                    raise ValueError("Copied training input")
    return x


def invoke(kind, folder, skill, packet):
    from openai import OpenAI, APIError

    folder.mkdir(parents=True, exist_ok=True)
    messages = [
        dict(role="system", content=skill),
        dict(
            role="user", content=json.dumps(packet, ensure_ascii=False, sort_keys=True)
        ),
    ]
    bind(folder / "input.json", messages)
    if (folder / "result.json").exists():
        return validate(kind, load(folder / "result.json"), packet)
    client = OpenAI(timeout=360, max_retries=0)
    for attempt in range(3):
        turn = folder / f"call-{attempt+1}"
        body = dict(
            model=OPT,
            temperature=0,
            messages=messages,
            response_format={"type": "json_object"},
        )
        bind(turn / "request.json", body)
        if not (turn / "response.json").exists():
            try:
                raw = client.chat.completions.create(**body).model_dump(mode="json")
            except APIError as exc:
                status = getattr(exc, "status_code", None)
                save(
                    turn / "error.json",
                    dict(status=status, error=type(exc).__name__, at=time.time()),
                )
                if retryable(status, type(exc).__name__, str(exc)):
                    raise ProviderOutage("Temporary optimizer error") from None
                raise RuntimeError(
                    f"Optimizer failed: {status} {type(exc).__name__}"
                ) from None
            save(turn / "response.json", raw)
        raw = load(turn / "response.json")
        if raw["model"] != OPT:
            raise ValueError("Unexpected optimizer model " + raw["model"])
        text = raw["choices"][0]["message"]["content"] or ""
        try:
            result = validate(kind, json.loads(text), packet)
        except (ValueError, TypeError) as e:
            messages = messages + [
                dict(role="assistant", content=text),
                dict(role="user", content="Correct JSON contract: " + str(e)),
            ]
            save(turn / "invalid.json", {"error": str(e)})
            continue
        save(folder / "result.json", result)
        return result
    raise ValueError(f"Three invalid {kind} handoffs in {folder}")
