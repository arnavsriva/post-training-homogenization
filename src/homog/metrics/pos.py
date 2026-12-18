"""Penn Treebank part-of-speech tags with spaCy, for the template metrics (D-049).

Same tagger setup as Shaib et al.'s `diversity` package (diversity/patterns/part_of_speech.py):
`en_core_web_sm` with only tok2vec and tagger enabled, fine-grained `tag_` of every token
(whitespace tokens included, as there).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class Tagger(Protocol):
    def fingerprint(self) -> dict[str, Any]: ...

    def tags(self, texts: Sequence[str]) -> list[list[str]]: ...


class SpacyTagger:
    def __init__(self, model: str = "en_core_web_sm") -> None:
        self.model = model
        self._nlp: Any = None

    def _load(self) -> Any:
        if self._nlp is None:
            import spacy

            self._nlp = spacy.load(self.model, enable=["tok2vec", "tagger"])
        return self._nlp

    def fingerprint(self) -> dict[str, Any]:
        import spacy

        nlp = self._load()
        return {
            "spacy": spacy.__version__,
            "model": self.model,
            "model_version": nlp.meta.get("version"),
            "attr": "tag_",
        }

    def tags(self, texts: Sequence[str]) -> list[list[str]]:
        nlp = self._load()
        return [[t.tag_ for t in doc] for doc in nlp.pipe(texts, batch_size=64)]
