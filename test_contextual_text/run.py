from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from model_loader import generate_contextual_text, load_local_t5_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate contextual text using the trained T5 model and tokenizer."
    )
    parser.add_argument("--topic", help="Topic of the conversation.", default="Travel")
    parser.add_argument("--answer", help="Learner answer to expand into context.")
    parser.add_argument("--learner-level", help="Learner proficiency level.", default="beginner")
    args = parser.parse_args()

    corrected_answer = (args.answer if args.answer is not None else input("Input learner answer: ")).strip()
    if not corrected_answer:
        parser.error("Please provide a learner answer.")

    model = load_local_t5_model(
        model_dir=PROJECT_DIR / "T5_Contextual_Text_Generation" / "fine_tuned_model",
        tokenizer_dir=PROJECT_DIR / "T5_Contextual_Text_Generation" / "fine_tuned_model",
    )

    conversation_history = [
        {
            "question": "Where do you like to go on weekends?",
            "answer": "I like going to the beach with my friends.",
        },
        {
            "question": "What do you enjoy there?",
            "answer": "I enjoy swimming and relaxing with my family.",
        },
    ]

    print("Contextual text:")
    print(
        generate_contextual_text(
            topic=args.topic,
            conversation_history=conversation_history,
            corrected_answer=corrected_answer,
            learner_level=args.learner_level,
        )
    )


if __name__ == "__main__":
    main()
