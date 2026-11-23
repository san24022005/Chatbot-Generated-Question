import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from model_loader import (
    generate_question_with_model,
    load_local_t5_model,
)


MODEL_DIR = Path(__file__).resolve().parent / "model"


def generate_question(
    context: str,
    conversation_history: list[dict[str, str]] | None = None,
    max_new_tokens: int = 64,
) -> str:
    model = load_local_t5_model(model_dir=MODEL_DIR, tokenizer_dir=MODEL_DIR)
    return generate_question_with_model(
        model,
        context,
        conversation_history,
        max_new_tokens=max_new_tokens,
    )
