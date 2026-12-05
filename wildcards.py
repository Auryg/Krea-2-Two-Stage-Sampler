import random
import re
from pathlib import Path

from aiohttp import web
import folder_paths
from server import PromptServer


WILDCARD_PATTERN = re.compile(r"__([^\r\n]+?)__")


def _wildcard_root():
    return (Path(folder_paths.base_path) / "wildcards").resolve()


def _wildcard_path(name):
    root = _wildcard_root()
    path = (root / (name + ".txt")).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".txt":
        raise ValueError(f"Wildcard must be a .txt file inside ComfyUI/wildcards: {name}")
    return path


@PromptServer.instance.routes.get("/ashen3/wildcards")
async def wildcard_files(request):
    root = _wildcard_root()
    names = sorted(
        path.relative_to(root).with_suffix("").as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix == ".txt" and path.resolve().is_relative_to(root)
    )
    return web.json_response(names)


def _expand_wildcards(text, search, seed=0):
    rng = random.Random(seed)
    candidates = {}
    phrase = search.strip().casefold()

    def expand(value, stack):
        def replace(match):
            name = match.group(1).strip()
            path = _wildcard_path(name)
            if path in stack:
                raise ValueError(f"Circular wildcard reference: {name}")
            if path not in candidates:
                if not path.is_file():
                    raise ValueError(f"Wildcard file not found: {name}.txt in ComfyUI/wildcards")
                lines = path.read_text(encoding="utf-8-sig").splitlines()
                candidates[path] = [
                    line.strip() for line in lines
                    if line.strip() and not line.lstrip().startswith("#") and phrase in line.casefold()
                ]
                if not candidates[path]:
                    raise ValueError(f"No usable lines in {name}.txt matching search {search!r}")
            return expand(rng.choice(candidates[path]), (*stack, path))

        return WILDCARD_PATTERN.sub(replace, value)

    return expand(text, ())


class AshenWildcard:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "dynamicPrompts": False, "tooltip": "Use __filename__ for files in ComfyUI/wildcards, or __folder/filename__ for subfolders."}),
                "search": ("STRING", {"default": "", "dynamicPrompts": False, "tooltip": "Only choose lines containing this word or phrase, ignoring case. Leave empty to use all lines."}),
            },
            "optional": {
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff, "tooltip": "Use -1 to generate a new seed each run, or supply a nonnegative seed to repeat the choices."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("text", "seed")
    FUNCTION = "generate"
    CATEGORY = "Ashen3"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def generate(self, text, search, unique_id=None, extra_pnginfo=None, seed=-1):
        if seed == -1:
            seed = random.SystemRandom().getrandbits(53)
        generated = _expand_wildcards(text, search, seed)
        if extra_pnginfo is not None:
            extra_pnginfo.setdefault("ashen3_wildcards", {})[str(unique_id)] = generated
            extra_pnginfo.setdefault("ashen3_wildcard_seeds", {})[str(unique_id)] = seed
            for node in extra_pnginfo.get("workflow", {}).get("nodes", []):
                if str(node["id"]) == str(unique_id):
                    node.setdefault("properties", {})["ashen3_generated_text"] = generated
                    node["properties"]["ashen3_seed"] = str(seed)
                    break
        return {"ui": {"text": [generated], "seed": [str(seed)]}, "result": (generated, seed)}
