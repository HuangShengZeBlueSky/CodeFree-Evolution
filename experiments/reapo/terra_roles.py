"""Three isolated instruction-driven roles. Only training evidence crosses this boundary."""

import json
import random
import re
import time

from gym_adapter import bind, load, save, trace_text, evidence
from study import HERE, OPT
from transport import ProviderOutage, retryable

from loop import HANDOFF

ROLES = tuple(k for k, _ in HANDOFF)


def skills(protocol="terra-1"):
    directory = {"terra-1": "terra", "paired": "paired"}[protocol]
    return {
        name: (HERE / "skills" / directory / name / "SKILL.md").read_text()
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


def panel(train, records, step, reference=None, *, paired=False):
    # No validation or test records are accepted by this function.
    if set(records) != {(n, 1) for n in train}:
        raise ValueError("Training panel coverage mismatch")
    if reference is not None and set(reference) != set(records):
        raise ValueError("Contrast must cover the same training cases")
    rng = random.Random(41 + step)
    selected = {}
    for score, limit in ((0, 12), (1, 6)):
        keys = sorted(n for n in train if records[n, 1][0] == score)
        rng.shuffle(keys)
        if reference and paired:
            # Keep persistent problems visible even if a large revision flips many cases.
            changed = [n for n in keys if reference[n, 1][0] != score]
            stable = [n for n in keys if reference[n, 1][0] == score]
            take = min(len(changed), max(limit - len(stable), 2 * limit // 3))
            keys = changed[:take] + stable + changed[take:]
        elif reference:
            keys.sort(key=lambda n: reference[n, 1][0] == score)
        for k in keys[:limit]:
            selected[k] = card(train[k], records[k, 1])
            if paired and reference is not None:
                other = card(train[k], reference[k, 1])
                selected[k]["comparison"] = {
                    key: other[key]
                    for key in ("score", "actual", "stage_outputs_in_order")
                }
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

    if kind not in ROLES:
        raise ValueError("Unknown role " + kind)
    nonempty("reason")
    if kind == "monitor":
        for f, v, num in [("failures", 0, 3), ("controls", 1, 2)]:
            pool = [k for k, c in p["panel"].items() if c["score"] == v]
            subset(f, pool, min(num, len(pool)))
        subset("priority", mods)
        if p.get("protocol") in ("paired", "race") and (
            len(x["failures"]) > 5 or len(x["controls"]) > 3
        ):
            raise ValueError("Choose at most five failures and three controls")
    if kind == "attribute":
        subset("scope", mods)
        for k in ["mechanism", "alternative", "prediction", "falsifier"]:
            nonempty(k)
        subset("cases", p["monitor"]["failures"], min(2, len(p["monitor"]["failures"])))
        if p.get("protocol") != "race" and p["round"] == 1 and set(x["scope"]) != mods:
            raise ValueError("Opening proposal must cover all active slots")
    if kind == "revise" and p.get("protocol") == "race":
        proposals = x.get("proposals")
        if not isinstance(proposals, list) or len(proposals) != 3:
            raise ValueError("Exactly three proposals required")
        seen = set()
        for i, item in enumerate(proposals):
            edits = item.get("edits") if isinstance(item, dict) else None
            allowed = set(p["diagnosis"]["scope"]) if i == 0 else mods
            if not isinstance(edits, dict) or not edits or not set(edits) <= allowed:
                raise ValueError("Invalid module scope in proposal " + str(i + 1))
            validate(
                "revise",
                item,
                dict(p, protocol="single", diagnosis={"scope": list(edits)}),
            )
            key = json.dumps({k: v.strip() for k, v in edits.items()}, sort_keys=True)
            if key in seen:
                raise ValueError("Provide three distinct edits")
            seen.add(key)
        return x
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


def messages_for(skill, packet):
    return [
        dict(role="system", content=skill),
        dict(
            role="user", content=json.dumps(packet, ensure_ascii=False, sort_keys=True)
        ),
    ]


def invoke(kind, folder, skill, packet, *, offline=False):
    """Use the saved request/response chain for recovery and for read-only audits."""
    messages = messages_for(skill, packet)

    def record(path, value):
        if offline:
            if load(path) != value:
                raise ValueError(f"Replay mismatch in {path}")
        else:
            bind(path, value)

    record(folder / "input.json", messages)
    cached = (folder / "result.json").exists()
    for attempt in range(3):
        turn = folder / f"call-{attempt+1}"
        body = dict(
            model=OPT,
            temperature=0,
            messages=messages,
            response_format={"type": "json_object"},
        )
        record(turn / "request.json", body)
        if not (turn / "response.json").exists():
            if offline or cached:
                raise ValueError(f"Missing saved optimizer response in {turn}")
            from openai import OpenAI, APIError

            client = OpenAI(timeout=360, max_retries=0)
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
        if raw.get("model") != OPT:
            raise ValueError(f"Unexpected optimizer model {raw.get('model')}")
        choices = raw.get("choices") or []
        text = (choices[0].get("message") or {}).get("content") if choices else ""
        if not isinstance(text, str):
            text = ""
        try:
            result = validate(kind, json.loads(text), packet)
        except (ValueError, TypeError) as e:
            messages = messages + [
                dict(role="assistant", content=text),
                dict(role="user", content="Correct JSON contract: " + str(e)),
            ]
            record(turn / "invalid.json", {"error": str(e)})
            continue
        if (turn / "invalid.json").exists():
            raise ValueError(f"Conflicting success and invalid marker at {turn}")
        if offline and len(list(folder.glob("call-*/response.json"))) != attempt + 1:
            raise ValueError(f"Unexpected extra responses in {folder}")
        record(folder / "result.json", result)
        return result
    # Preserve the original three calls and only normalize an unambiguous
    # metadata nesting error in the last response. Recheck every edit.
    if kind == "revise" and packet.get("protocol") != "race":
        try:
            result = recover_nested_metadata(json.loads(text), packet)
        except (TypeError, ValueError):
            pass
        else:
            record(
                folder / "recovery.json",
                {"source": "call-3", "moved": ["reason", "risk"]},
            )
            record(folder / "result.json", result)
            return result
    raise ValueError(f"Three invalid {kind} handoffs in {folder}")


def recover_nested_metadata(reply, packet):
    if (
        not isinstance(reply, dict)
        or set(reply) != {"edits"}
        or not isinstance(reply["edits"], dict)
    ):
        raise ValueError("Unexpected response shape")
    scope = set(packet["diagnosis"]["scope"])
    fields = {"reason", "risk"}
    if scope & fields or set(reply["edits"]) != scope | fields:
        raise ValueError("Ambiguous edit scope")
    edits = dict(reply["edits"])
    result = dict(reason=edits.pop("reason"), risk=edits.pop("risk"), edits=edits)
    return validate("revise", result, packet)
