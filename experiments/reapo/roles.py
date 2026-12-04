"""Two independent model contexts with discovery-only tools and a replayable API log."""

import json
from openai import OpenAI, APIError
from transport import ProviderOutage, retryable
from gym_adapter import MODEL, load, save, trace_text

TEXT = {"type": "string"}
ACTION = {"type": "string", "enum": ["edit", "skip"]}


def obj(fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def identifiers(allowed):
    choices = list(allowed)
    item = {"type": "string", "enum": choices} if choices else {"type": "string"}
    return {
        "type": "array",
        "items": item,
        "maxItems": len(choices),
        "description": "Exact IDs only. Put explanations in reason.",
    }


def tool(name, description, parameters):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def log(path, record):
    with path.open("a") as f:
        print(json.dumps(record, ensure_ascii=False), file=f)


def original_excerpts(cards, diagnosis):
    """Ground the handoff in labeled originals, with full spans available by tool."""
    excerpts = {}
    for name in dict.fromkeys(diagnosis["failures"] + diagnosis["controls"]):
        card = cards[name]
        gold, actual = card["expected"], card["actual"]
        if isinstance(gold, dict):
            gold = gold.get("answer", gold.get("gold_titles", gold))
        if isinstance(actual, dict):
            if "retrieved_docs" in actual:
                actual = [doc.split(" | ", 1)[0] for doc in actual["retrieved_docs"]]
            else:
                actual = actual.get("answer", actual)
        excerpts[name] = dict(
            inputs=card["inputs"],
            reference=gold,
            prediction=actual,
            score=card["score"],
        )
    return excerpts


def role(kind, folder, skill, parent, cards, paths, history, diagnosis=None):
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "result.json"
    if dest.is_file():
        return load(dest)
    if kind == "attribute":
        schema = obj(
            dict(
                action=ACTION,
                reason=TEXT,
                failures=identifiers(k for k in cards if cards[k]["score"] == 0),
                controls=identifiers(k for k in cards if cards[k]["score"] == 1),
                scope=identifiers(parent),
                prediction=TEXT,
                falsifier=TEXT,
            )
        )
    else:
        schema = obj(
            dict(
                action=ACTION,
                reason=TEXT,
                edits={
                    "type": "array",
                    "items": obj(
                        dict(
                            module={"type": "string", "enum": diagnosis["scope"]},
                            instruction=TEXT,
                        )
                    ),
                },
            )
        )
    tools = [
        tool(
            "read_case",
            "Read the original labeled case card, or page through recorded solver model spans.",
            obj(
                dict(
                    name={"type": "string", "enum": list(cards)},
                    section={"type": "string", "enum": ["card", "trace"]},
                    offset={"type": "integer", "minimum": 0},
                )
            ),
        ),
        tool("submit", "Submit the role handoff.", schema),
    ]
    index = [
        dict(
            name=k, score=v["score"], input=str(next(iter(v["inputs"].values())))[:220]
        )
        for k, v in cards.items()
    ]
    packet = dict(parent=parent, discovery=index, history=history)
    if diagnosis is not None:
        packet["diagnosis"] = diagnosis
        packet["original_case_evidence"] = original_excerpts(cards, diagnosis)
        save(folder / "original_case_evidence.json", packet["original_case_evidence"])
    messages = [
        dict(role="system", content=skill),
        dict(role="user", content=json.dumps(packet, ensure_ascii=False)),
    ]
    client = OpenAI(timeout=180, max_retries=3)
    checkpoint = folder / "conversation.json"
    reads = set()
    completed = 0
    if checkpoint.is_file():
        state = load(checkpoint)
        if state["messages"][:2] != messages or state["tools"] != tools:
            raise ValueError(f"Role inputs changed while resuming {folder}")
        messages = state["messages"]
        reads = set(state["reads"])
        completed = state["completed"]
    for turn in range(completed, 20):
        body = dict(
            model=MODEL,
            temperature=0,
            max_tokens=3200,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        log(folder / "api.jsonl", {"request": body})
        try:
            reply = client.chat.completions.create(**body)
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            log(folder / "api.jsonl", dict(error=type(exc).__name__, status=status))
            if retryable(status, type(exc).__name__, str(exc)):
                raise ProviderOutage(f"Provider outage in {folder}") from exc
            raise
        log(folder / "api.jsonl", {"response": reply.model_dump(exclude_none=True)})
        msg = reply.choices[0].message
        messages.append(
            dict(
                role="assistant",
                content=msg.content or "",
                tool_calls=[c.model_dump() for c in msg.tool_calls or []],
            )
        )
        if not msg.tool_calls:
            messages[-1].pop("tool_calls")
            messages.append(dict(role="user", content="Use read_case or submit."))
        seen_before_reply = reads | set(packet.get("original_case_evidence", {}))
        for call in msg.tool_calls or []:
            try:
                v = json.loads(call.function.arguments)
                if call.function.name == "read_case":
                    name = v["name"]
                    section = v["section"]
                    offset = v["offset"]
                    if (
                        name not in cards
                        or section not in ("card", "trace")
                        or type(offset) is not int
                        or offset < 0
                    ):
                        raise ValueError(
                            "Choose a listed discovery case and a nonnegative offset"
                        )
                    data = (
                        json.dumps(cards[name], ensure_ascii=False)
                        if section == "card"
                        else trace_text(paths[name])
                    )
                    result = dict(
                        text=data[offset : offset + 5500],
                        total_chars=len(data),
                        next_offset=min(len(data), offset + 5500),
                    )
                    if section == "card" and offset == 0:
                        reads.add(name)
                elif call.function.name == "submit":
                    if (
                        v.get("action") not in ("skip", "edit")
                        or not str(v.get("reason", "")).strip()
                    ):
                        raise ValueError("Supply action and reason")
                    if len(seen_before_reply) < min(2, len(cards)):
                        raise ValueError(
                            "Read at least two original discovery cards before making a decision"
                        )
                    if v["action"] == "edit":
                        if kind == "attribute":
                            failure, control, scope = map(
                                set, (v["failures"], v["controls"], v["scope"])
                            )
                            if (
                                len(failure) < 2
                                or not failure <= seen_before_reply
                                or any(cards[k]["score"] != 0 for k in failure)
                            ):
                                raise ValueError(
                                    "Use only case IDs from prior tool replies. Inspected failed IDs: "
                                    + str(
                                        sorted(
                                            k
                                            for k in seen_before_reply
                                            if cards[k]["score"] == 0
                                        )
                                    )
                                )
                            if (
                                not control <= seen_before_reply
                                or any(cards[k]["score"] != 1 for k in control)
                                or (
                                    any(c["score"] for c in cards.values())
                                    and not control
                                )
                            ):
                                raise ValueError(
                                    "Use only case IDs. Inspected passing IDs: "
                                    + str(
                                        sorted(
                                            k
                                            for k in seen_before_reply
                                            if cards[k]["score"] == 1
                                        )
                                    )
                                )
                            if (
                                not 1 <= len(scope) <= 2
                                or not scope <= parent.keys()
                                or not all(
                                    v.get(k, "").strip()
                                    for k in ("prediction", "falsifier")
                                )
                            ):
                                raise ValueError(
                                    "Declare one or two editable modules, a prediction and a falsifier"
                                )
                        else:
                            if (
                                not set(diagnosis["failures"] + diagnosis["controls"])
                                <= seen_before_reply
                            ):
                                raise ValueError(
                                    "Inspect the original cards cited by the attributor"
                                )
                            edits = v["edits"]
                            keys = [e["module"] for e in edits]
                            if (
                                not keys
                                or len(set(keys)) != len(keys)
                                or not set(keys) <= set(diagnosis["scope"])
                            ):
                                raise ValueError(
                                    "Edit only distinct modules inside the approved scope"
                                )
                            for e in edits:
                                if (
                                    not 8 <= len(e["instruction"].strip()) <= 10000
                                    or e["instruction"] == parent[e["module"]]
                                ):
                                    raise ValueError(
                                        "Each replacement must be a changed, loadable instruction"
                                    )
                    log(
                        folder / "tools.jsonl",
                        dict(tool="submit", accepted=True, reads=sorted(reads)),
                    )
                    save(dest, v)
                    return v
                else:
                    raise ValueError("Unknown tool")
            except (TypeError, ValueError, KeyError) as exc:
                result = {"error": str(exc)}
            log(
                folder / "tools.jsonl",
                dict(
                    tool=call.function.name, args=call.function.arguments, result=result
                ),
            )
            messages.append(
                dict(
                    role="tool",
                    tool_call_id=call.id,
                    content=json.dumps(result, ensure_ascii=False),
                )
            )
        # Persist only after all tool replies are assembled. Retrying a failed
        # provider call then sends the exact same context, including prior reads.
        save(
            checkpoint,
            dict(
                messages=messages, reads=sorted(reads), completed=turn + 1, tools=tools
            ),
        )
    checkpoint.replace(folder / "exhausted-conversation.json")
    raise RuntimeError(f"Role exhausted its tool turns: {folder}")
