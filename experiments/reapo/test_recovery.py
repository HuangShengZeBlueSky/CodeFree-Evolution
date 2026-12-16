import unittest
from terra_roles import recover_nested_metadata


class RecoveryTests(unittest.TestCase):
    def test_only_unambiguous_metadata_is_relocated(self):
        p = dict(parent={"solve": "base"}, panel={}, diagnosis={"scope": ["solve"]})
        v = dict(
            solve="A complete updated instruction that should survive verbatim.",
            reason="r",
            risk="x",
        )
        out = recover_nested_metadata({"edits": v}, p)
        self.assertEqual(out["edits"], {"solve": v["solve"]})
        self.assertEqual(len(v), 3)
        for reply in [
            dict(edits=v, reason="duplicate"),
            dict(edits=dict(v, other="x")),
            dict(edits=dict(v, solve="too short")),
            dict(edits=dict(v, risk="")),
        ]:
            with self.assertRaises(ValueError):
                recover_nested_metadata(reply, p)
