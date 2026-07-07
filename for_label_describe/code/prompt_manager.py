from __future__ import annotations

from pathlib import Path
from string import Template


class PromptManager:
    def __init__(self, prompts_dir: Path, config: dict):
        self.prompts_dir = Path(prompts_dir)
        self._config = config
        self._cache: dict[str, Template] = {}

    def _load_template(self, name: str) -> Template:
        if name in self._cache:
            return self._cache[name]
        path = self.prompts_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        tmpl = Template(content)
        self._cache[name] = tmpl
        return tmpl

    def render(self, name: str, **kwargs) -> str:
        tmpl = self._load_template(name)
        return tmpl.safe_substitute(**kwargs)
