"""Questions to MediaPipe Decision Maker about a page's title and text. `p_brand` is the U1 E1 question: does the page
present itself as the brand it names? `p_signin` is the U2 brand-free sign-in question.

libmediapipe contains a usage-logging endpoint (play.googleapis.com), so run model calls with no network:
`unshare --map-current-user -n uv run --offline ...`.
"""

from pathlib import Path
from typing import Literal

from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision.decision_maker import (BooleanQuestion, ChoiceQuestion, DecisionMaker,
                                                            DecisionMakerOptions)

TEXT_CHARS = 1000
MAX_NUM_TOKENS = 512
OTHER = "A different company or the site's own business."
SIGNIN = "The page asks the visitor to sign in or enter a password."
_DELEGATES = {"gpu": BaseOptions.Delegate.GPU, "cpu": BaseOptions.Delegate.CPU}
# Change a question's version when the question changes, and both when the context or the model changes, so cached
# probabilities are not reused.
VERSION = "e1-choice-np-1000c-512t-eg2-270m"
SIGNIN_VERSION = "signin-bool-1000c-512t-eg2-270m"


def _context(title: str, text: str) -> str:
    return f"Title: {title}\nText: {text[:TEXT_CHARS]}"


class Verifier:
    """Decision Maker questions on EmbeddingGemma 2 Text 270M."""

    def __init__(self, model_path: str | Path, device: Literal["gpu", "cpu"] = "gpu"):
        base = BaseOptions(model_asset_path=str(model_path), delegate=_DELEGATES[device])
        self._maker = DecisionMaker.create_from_options(DecisionMakerOptions(base_options=base, max_num_tokens=MAX_NUM_TOKENS))
        self._questions: dict[tuple[str, str], ChoiceQuestion] = {}
        self._signin = BooleanQuestion(condition=SIGNIN, normalize_prior=False)

    def p_brand(self, title: str, text: str, name: str, description: str) -> float:
        """Probability that the page is the brand rather than another company or the site's own business."""
        question = self._questions.get((name, description))
        if question is None:
            brand = f"{name}: {description}." if description else f"{name}."
            question = ChoiceQuestion(criteria={"brand": brand, "other": OTHER}, normalize_prior=True)
            self._questions[name, description] = question
        return self._maker.evaluate_choice(_context(title, text), question).probabilities["brand"]

    def p_signin(self, title: str, text: str) -> float:
        """Probability that the page asks the visitor to sign in or enter a password, whatever brand it names."""
        return self._maker.evaluate_boolean(_context(title, text), self._signin).probability_true

    def close(self) -> None:
        self._maker.close()

    def __enter__(self) -> "Verifier":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
