import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from roles import role


class Item:
    def __init__(self, id, name, arguments):
        self.id = id
        self.function = SimpleNamespace(name=name, arguments=arguments)

    def model_dump(self):
        return dict(id=self.id, type="function", function=vars(self.function))


def reply(*calls):
    msg = SimpleNamespace(content="", tool_calls=calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)], model_dump=lambda **kwargs: {}
    )


class ResumeTests(unittest.TestCase):
    def test_interrupted_role_keeps_tool_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cards = {
                k: dict(
                    score=0,
                    inputs={"problem": "P"},
                    expected={"answer": 1},
                    actual={"answer": 2},
                )
                for k in ["a", "b"]
            }
            args = (
                "attribute",
                folder,
                "skill",
                {"solve": "instructions"},
                cards,
                {},
                [],
            )
            first = reply(
                Item("r1", "read_case", '{"name":"a","section":"card","offset":0}'),
                Item("r2", "read_case", '{"name":"b","section":"card","offset":0}'),
            )
            requests = []

            def interrupt(**body):
                requests.append(copy.deepcopy(body))
                if len(requests) == 1:
                    return first
                raise OSError("simulated interruption")

            with patch("roles.OpenAI") as api:
                api.return_value.chat.completions.create.side_effect = interrupt
                with self.assertRaises(OSError):
                    role(*args)
            finish = reply(Item("s", "submit", '{"action":"skip","reason":"mixed"}'))
            with patch("roles.OpenAI") as api:

                def resumed(**body):
                    self.assertEqual(body, requests[-1])
                    return finish

                api.return_value.chat.completions.create.side_effect = resumed
                self.assertEqual(role(*args)["action"], "skip")
                api.return_value.chat.completions.create.assert_called_once()
