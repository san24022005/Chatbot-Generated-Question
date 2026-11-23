from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from model_loader import (
    LoadedModel,
    build_question_generation_input,
    generate_question_with_model,
)


class QuestionGenerationInputTests(unittest.TestCase):
    def test_builds_training_prompt_without_history(self):
        self.assertEqual(
            build_question_generation_input("  A short story.  "),
            "generate next question: context: A short story. history: ",
        )

    def test_builds_prompt_with_only_the_last_five_turns(self):
        history = [
            {"question": f"Question {index}?", "answer": f"Answer {index}."}
            for index in range(6)
        ]

        self.assertEqual(
            build_question_generation_input("Story.", history),
            "generate next question: context: Story. history: "
            "Question: Question 1? Answer: Answer 1. "
            "Question: Question 2? Answer: Answer 2. "
            "Question: Question 3? Answer: Answer 3. "
            "Question: Question 4? Answer: Answer 4. "
            "Question: Question 5? Answer: Answer 5.",
        )

    def test_uses_consistent_question_generation_settings(self):
        loaded_model = LoadedModel(
            model=torch.nn.Identity(),
            tokenizer=object(),
            max_input_tokens=512,
        )
        with patch("model_loader._generate", return_value="What happened next?") as generate:
            result = generate_question_with_model(loaded_model, "A story.")

        self.assertEqual(result, "What happened next?")
        generate.assert_called_once_with(
            loaded_model,
            "generate next question: context: A story. history: ",
            max_output_tokens=64,
            no_repeat_ngram_size=2,
            repetition_penalty=2.5,
            early_stopping=True,
        )


if __name__ == "__main__":
    unittest.main()
