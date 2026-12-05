import asyncio
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, PngImagePlugin


folder_paths = SimpleNamespace(base_path="")
routes = SimpleNamespace(get=lambda path: lambda function: function)
server = SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(routes=routes)))
spec = importlib.util.spec_from_file_location("ashen_wildcards", Path(__file__).parents[1] / "wildcards.py")
wildcards = importlib.util.module_from_spec(spec)
with patch.dict("sys.modules", {"folder_paths": folder_paths, "server": server}):
    spec.loader.exec_module(wildcards)


class WildcardTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        folder_paths.base_path = self.directory.name
        self.root = Path(self.directory.name) / "wildcards"
        self.root.mkdir()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8-sig")
        return path

    def test_filter_and_independent_uniform_choices(self):
        self.write("outfits.txt", "# red comment\n\nRed coat\nblue jacket\nred dress\n")
        with patch.object(wildcards.random, "Random") as seeded_random:
            rng = seeded_random.return_value
            rng.choice.side_effect = ["Red coat", "red dress"]
            self.assertEqual(wildcards._expand_wildcards("__outfits__ / __outfits__", " RED ", 42), "Red coat / red dress")
            self.assertEqual(rng.choice.call_count, 2)
            self.assertEqual(rng.choice.call_args_list[0].args[0], ["Red coat", "red dress"])
            self.assertEqual(rng.choice.call_args_list[1].args[0], ["Red coat", "red dress"])
            seeded_random.assert_called_once_with(42)

    def test_phrase_unicode_and_empty_search(self):
        self.write("places.txt", "quiet CAFÉ corner\na busy café\n")
        self.assertEqual(wildcards._expand_wildcards("__places__", "café corner"), "quiet CAFÉ corner")
        self.assertIn(wildcards._expand_wildcards("__places__", ""), ["quiet CAFÉ corner", "a busy café"])
        self.assertEqual(wildcards._expand_wildcards("plain text", "absent"), "plain text")

    def test_nested_and_circular_references(self):
        self.write("outer.txt", "a __sub/inner__\n")
        self.write("sub/inner.txt", "coat\n")
        self.assertEqual(wildcards._expand_wildcards("__outer__", ""), "a coat")
        self.write("sub/inner.txt", "__outer__\n")
        with self.assertRaisesRegex(ValueError, "Circular wildcard"):
            wildcards._expand_wildcards("__outer__", "")

    def test_files_and_dropdown_refresh(self):
        self.write("sub/one.txt", "old\n")
        self.write("ignored.csv", "not a wildcard")
        self.assertEqual(wildcards._expand_wildcards("__sub/one__", ""), "old")
        self.write("sub/one.txt", "new\n")
        self.assertEqual(wildcards._expand_wildcards("__sub/one__", ""), "new")
        self.assertEqual(json.loads(asyncio.run(wildcards.wildcard_files(None)).text), ["sub/one"])
        self.write("two.txt", "another\n")
        self.assertEqual(json.loads(asyncio.run(wildcards.wildcard_files(None)).text), ["sub/one", "two"])

    def test_clear_errors_and_path_containment(self):
        self.write("empty.txt", "\n# comment\n")
        self.write("one.txt", "coat\n")
        for text, search, error in [("__missing__", "", "not found"), ("__empty__", "", "No usable lines"), ("__one__", "hat", "No usable lines")]:
            with self.subTest(text=text, search=search), self.assertRaisesRegex(ValueError, error):
                wildcards._expand_wildcards(text, search)
        outside = Path(self.directory.name) / "outside.txt"
        outside.write_text("outside", encoding="utf-8")
        for name in ("../outside", str(outside.with_suffix(""))):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "inside ComfyUI/wildcards"):
                wildcards._expand_wildcards(f"__{name}__", "")

    def test_image_metadata_contains_current_expansion(self):
        self.write("one.txt", "first result\n")
        node = {"id": 7, "properties": {}, "widgets_values": ["__one__", ""]}
        extra = {"workflow": {"nodes": [node]}}
        sampler = wildcards.AshenWildcard()
        sampler.generate("__one__", "", unique_id="7", extra_pnginfo=extra, seed=42)
        self.write("one.txt", "second result\n")
        output = sampler.generate("__one__", "", unique_id="7", extra_pnginfo=extra, seed=42)
        self.assertEqual(output, {"ui": {"text": ["second result"], "seed": ["42"]}, "result": ("second result", 42)})
        metadata = PngImagePlugin.PngInfo()
        for key, value in extra.items():
            metadata.add_text(key, json.dumps(value))
        buffer = io.BytesIO()
        Image.new("RGB", (1, 1)).save(buffer, format="PNG", pnginfo=metadata)
        buffer.seek(0)
        with Image.open(buffer) as image:
            saved_node = json.loads(image.info["workflow"])["nodes"][0]
            self.assertEqual(saved_node["properties"]["ashen3_generated_text"], "second result")
            self.assertEqual(saved_node["widgets_values"], ["__one__", ""])
            self.assertEqual(json.loads(image.info["ashen3_wildcards"])["7"], "second result")
            self.assertEqual(saved_node["properties"]["ashen3_seed"], "42")
            self.assertEqual(json.loads(image.info["ashen3_wildcard_seeds"])["7"], 42)
        self.assertTrue(math.isnan(sampler.IS_CHANGED()))

    def test_api_execution_without_workflow(self):
        self.write("one.txt", "result\n")
        extra = {}
        output = wildcards.AshenWildcard().generate("__one__", "", unique_id="api", extra_pnginfo=extra, seed=0)
        self.assertEqual(extra, {"ashen3_wildcards": {"api": "result"}, "ashen3_wildcard_seeds": {"api": 0}})
        self.assertEqual(output["result"], ("result", 0))

    def test_supplied_seed_repeats_nested_and_filtered_choices(self):
        self.write("outer.txt", "red __inner__\nred __inner__!\nblue ignored\n")
        self.write("inner.txt", "red coat\nred dress\nblue ignored\n")
        text = "__outer__ / __inner__ / __outer__"
        node = wildcards.AshenWildcard()
        first = node.generate(text, "red", seed=1234)
        self.assertEqual(first, node.generate(text, "red", seed=1234))
        results = {node.generate(text, "red", seed=seed)["result"][0] for seed in range(10)}
        self.assertGreater(len(results), 1)
        with patch.object(wildcards.random, "SystemRandom") as system_random:
            node.generate(text, "red", seed=0)
            system_random.assert_not_called()

    def test_automatic_seed_is_returned_and_can_be_reused(self):
        self.write("one.txt", "coat\ndress\njacket\n")
        node = wildcards.AshenWildcard()
        with patch.object(wildcards.random, "SystemRandom") as system_random:
            system_random.return_value.getrandbits.side_effect = [9007199254740991, 17]
            automatic = node.generate("__one__ / __one__", "")
            second = node.generate("__one__ / __one__", "", seed=-1)
            self.assertEqual(system_random.return_value.getrandbits.call_count, 2)
            self.assertEqual(automatic["result"][1], 9007199254740991)
            self.assertEqual(second["result"][1], 17)
            self.assertEqual(automatic["ui"]["seed"], ["9007199254740991"])
            self.assertEqual(automatic, node.generate("__one__ / __one__", "", seed=automatic["result"][1]))


if __name__ == "__main__":
    unittest.main()
