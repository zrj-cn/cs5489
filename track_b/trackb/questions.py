"""Per-class binary questions and the shared visual context text.

One question per action class; all questions about one contact sheet share
the same image and context, so backends can encode the visual evidence once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Question:
    qid: str              # stable id, used as the API question key
    class_name: str       # "" for auxiliary questions (e.g. background)
    class_index: int      # -1 for auxiliary questions
    text: str


class QuestionSet:
    """Builds recognition / detection questions from the `questions` config."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        classes = cfg.get("classes")
        if not classes:
            raise ValueError("questions.classes must list the action classes")
        self.class_names: list[str] = []
        self._desc: dict[str, dict[str, str]] = {}
        for name, spec in classes.items():
            if isinstance(spec, str) or spec is None:
                spec = {"description": spec or name}
            self.class_names.append(name)
            self._desc[name] = dict(spec)
        self.templates = {
            "recognition": cfg.get("recognition_template",
                                   "Do these frames show {description}?"),
            "detection": cfg.get("detection_template",
                                 "Is {description} happening in the highlighted center frame?"),
        }
        self.contexts = {
            "recognition": cfg.get("recognition_context", ""),
            "detection": cfg.get("detection_context", ""),
        }
        self.background = cfg.get("background_question") or {}

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    def descriptions(self) -> list[str]:
        """Class descriptions in class order (options for multiple-choice backends)."""
        return [self._desc[n].get("description", n) for n in self.class_names]

    def class_questions(self, task: str) -> list[Question]:
        if task not in self.templates:
            raise ValueError(f"task must be recognition or detection, got {task!r}")
        out = []
        for i, name in enumerate(self.class_names):
            d = self._desc[name]
            text = d.get(task) or self.templates[task].format(name=name, **{
                "description": d.get("description", name)})
            out.append(Question(f"c{i:02d}_{name}", name, i, text.strip()))
        return out

    def questions(self, task: str) -> list[Question]:
        """Class questions, plus the optional background question last."""
        qs = self.class_questions(task)
        bg = self.background.get(task) if isinstance(self.background, dict) else None
        if bg:
            qs.append(Question("background", "", -1, bg.strip()))
        return qs

    def context(self, task: str, **fields: Any) -> str:
        tmpl = self.contexts[task]
        try:
            return tmpl.format(**fields).strip()
        except KeyError as e:
            raise KeyError(f"questions.{task}_context uses unknown field {e}; "
                           f"available: {sorted(fields)}") from None
