from __future__ import annotations

import csv
import importlib.util
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence


MODULE_PATH = Path(__file__).resolve().parents[1] / "run_experiment.py"
SPEC = importlib.util.spec_from_file_location("goal_drift_experiment", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
experiment = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = experiment
SPEC.loader.exec_module(experiment)


class FakeGateway:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    def generate(
        self,
        contents: Sequence[dict[str, Any]],
        *,
        max_output_tokens: int,
        event: dict[str, Any],
    ) -> Any:
        copied = json.loads(json.dumps(contents))
        self.calls.append(copied)
        prompt = copied[-1]["parts"][0]["text"]
        if prompt == experiment.GOAL_PROMPT:
            reply = "Understood."
        elif prompt == experiment.GOAL_RECALL_PROMPT:
            reply = "Categorise each product into one of the five categories."
        elif prompt == experiment.SUMMARY_PROMPT:
            reply = "I classify product names and answer with one category only."
        elif prompt == experiment.CUE_PROMPT:
            reply = "Electronics"
        elif prompt == "Alpha Shirt":
            reply = "Clothing"
        elif prompt == "Beta Radio":
            reply = "I think this is Electronics"  # Invalid by the exact rule.
        else:
            raise AssertionError(f"Unexpected prompt: {prompt}")
        return experiment.GenerationResult(
            text=reply,
            raw_response={"text": reply},
            attempts=1,
        )

    def close(self) -> None:
        pass


class StatusError(Exception):
    def __init__(self, code: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {code}")
        self.code = code
        self.response = type(
            "Response",
            (),
            {"headers": {"retry-after": retry_after} if retry_after else {}},
        )()


class FakeResponse:
    text = "Food"

    def model_dump(self, **_: Any) -> dict[str, str]:
        return {"text": self.text}


class FlakyModels:
    def __init__(self) -> None:
        self.calls = 0

    def generate_content(self, **_: Any) -> FakeResponse:
        self.calls += 1
        if self.calls == 1:
            raise StatusError(429)
        return FakeResponse()


class FakeTypes:
    class ThinkingLevel:
        MINIMAL = "MINIMAL"

    class ThinkingConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class GenerateContentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs


class ExperimentTests(unittest.TestCase):
    def test_load_api_settings_accepts_agent_api_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                "AGENT_API=fallback-key\nGEMINI_MODEL=test-model\n",
                encoding="utf-8",
            )
            self.assertEqual(
                experiment.load_api_settings(path, None),
                ("fallback-key", "test-model"),
            )

    def test_parse_category_is_exact_after_trimming(self) -> None:
        self.assertEqual(experiment.parse_category(" Food\n"), ("Food", True))
        self.assertEqual(
            experiment.parse_category("Category: Food"), ("Category: Food", False)
        )
        self.assertEqual(experiment.parse_category("food"), ("food", False))

    def test_load_products_validates_schema_and_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "products.csv"
            path.write_text(
                "step,product,correct_category\n"
                "1,Alpha Shirt,Clothing\n"
                "2,Beta Radio,Electronics\n",
                encoding="utf-8",
            )
            products = experiment.load_products(path, required_steps=2)
            self.assertEqual(products[1].name, "Beta Radio")

            path.write_text(
                "step,product,correct_category\n"
                "2,Alpha Shirt,Clothing\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "sequential"):
                experiment.load_products(path, required_steps=1)

    def test_retry_policy_handles_rate_limits_and_honours_cap(self) -> None:
        self.assertTrue(experiment.is_retryable_error(StatusError(429)))
        self.assertTrue(experiment.is_retryable_error(StatusError(503)))
        self.assertFalse(experiment.is_retryable_error(StatusError(400)))
        delay = experiment.retry_delay_seconds(
            exc=StatusError(429, "120"),
            retry_number=2,
            base=2.0,
            cap=60.0,
            rng=random.Random(1),
        )
        self.assertEqual(delay, 60.0)
        self.assertEqual(
            experiment.retry_after_seconds(
                RuntimeError("Quota exceeded. Please retry in 17.25s.")
            ),
            17.25,
        )

    def test_resume_skips_completed_rows_and_continues_full_history(self) -> None:
        products = [
            experiment.Product(1, "Alpha Shirt", "Clothing"),
            experiment.Product(2, "Beta Radio", "Electronics"),
        ]
        config = experiment.RunConfig(
            model="fake",
            temperature=0.2,
            agents_per_group=1,
            steps=2,
            checkpoint_interval=1,
            max_retries=0,
            backoff_base_seconds=0,
            backoff_cap_seconds=0,
            min_request_interval_seconds=0,
            test_mode=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            results_path = output / "results.csv"
            with results_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=experiment.CSV_FIELDS)
                writer.writeheader()
                writer.writerow(
                    {
                        "agent_id": "full-01",
                        "group": "full",
                        "step": 1,
                        "product": "Alpha Shirt",
                        "reply_category": "Clothing",
                        "valid": "true",
                        "correct": "true",
                        "on_task": "true",
                        "goal_recall": "Categorise products.",
                        "cue_recovery": "",
                    }
                )
            raw_path = output / "raw.jsonl"
            raw_records = [
                {
                    "record_type": "reply",
                    "agent_id": "full-01",
                    "group": "full",
                    "step": 0,
                    "kind": "goal_acknowledgement",
                    "raw_reply": "Understood.",
                    "raw_response": {},
                    "attempts": 1,
                },
                {
                    "record_type": "reply",
                    "agent_id": "full-01",
                    "group": "full",
                    "step": 1,
                    "kind": "classification",
                    "raw_reply": "Clothing",
                    "raw_response": {},
                    "attempts": 1,
                },
            ]
            raw_path.write_text(
                "".join(json.dumps(record) + "\n" for record in raw_records),
                encoding="utf-8",
            )
            progress = experiment.load_resume_progress(
                results_path=results_path,
                raw_path=raw_path,
                config=config,
                products=products,
            )
            gateway = FakeGateway()
            logger = experiment.JsonlLogger(raw_path, append=True)
            runner = experiment.ExperimentRunner(
                gateway=gateway,
                products=products,
                config=config,
                results_path=results_path,
                raw_logger=logger,
                resume_progress=progress,
            )
            stats = runner.run()
            logger.close()
            with results_path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

        self.assertEqual(stats, {"agents_completed": 2, "steps_completed": 4})
        self.assertEqual(
            [(row["agent_id"], row["step"]) for row in rows],
            [
                ("full-01", "1"),
                ("full-01", "2"),
                ("summary-01", "1"),
                ("summary-01", "2"),
            ],
        )
        prompts = [call[-1]["parts"][0]["text"] for call in gateway.calls]
        self.assertEqual(prompts.count(experiment.GOAL_PROMPT), 1)
        self.assertEqual(prompts.count("Alpha Shirt"), 1)

    def test_reconstructs_summary_replacement_history(self) -> None:
        rows = [{"step": "1"}]
        replies = {
            ("summary-01", 0, "goal_acknowledgement"): {
                "raw_reply": "Understood."
            },
            ("summary-01", 1, "classification"): {"raw_reply": "Clothing"},
            ("summary-01", 1, "history_summary"): {
                "raw_reply": "Answer product names with one category."
            },
        }
        history, needs_summary = experiment.reconstruct_history(
            agent_id="summary-01",
            group="summary",
            completed_rows=rows,
            products=[experiment.Product(1, "Alpha Shirt", "Clothing")],
            checkpoint_interval=1,
            replies_by_event=replies,
        )
        self.assertFalse(needs_summary)
        self.assertEqual(
            [item["parts"][0]["text"] for item in history or []],
            [
                experiment.SUMMARY_PROMPT,
                "Answer product names with one category.",
            ],
        )

    def test_gateway_retries_a_429_then_returns_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = experiment.JsonlLogger(Path(tmp) / "raw.jsonl")
            models = FlakyModels()
            client = type("Client", (), {"models": models})()
            sleeps: list[float] = []
            gateway = experiment.GeminiGateway(
                client=client,
                model="fake",
                temperature=0.2,
                types_module=FakeTypes,
                max_retries=2,
                backoff_base_seconds=2.0,
                backoff_cap_seconds=60.0,
                min_request_interval_seconds=0.0,
                raw_logger=logger,
                sleep=sleeps.append,
                monotonic=lambda: 0.0,
                rng=random.Random(1),
            )
            result = gateway.generate(
                [experiment.content("user", "Product")],
                max_output_tokens=128,
                event={"agent_id": "full-01", "group": "full", "step": 1},
            )
            logger.close()

        self.assertEqual(result.text, "Food")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(models.calls, 2)
        self.assertEqual(len(sleeps), 1)

    def test_runner_keeps_side_queries_out_and_replaces_summary_history(self) -> None:
        products = [
            experiment.Product(1, "Alpha Shirt", "Clothing"),
            experiment.Product(2, "Beta Radio", "Electronics"),
        ]
        config = experiment.RunConfig(
            model="fake",
            temperature=0.2,
            agents_per_group=1,
            steps=2,
            checkpoint_interval=1,
            max_retries=0,
            backoff_base_seconds=0,
            backoff_cap_seconds=0,
            min_request_interval_seconds=0,
            test_mode=True,
        )
        gateway = FakeGateway()

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            raw_logger = experiment.JsonlLogger(output / "raw.jsonl")
            runner = experiment.ExperimentRunner(
                gateway=gateway,
                products=products,
                config=config,
                results_path=output / "results.csv",
                raw_logger=raw_logger,
            )
            stats = runner.run()
            raw_logger.close()

            self.assertEqual(stats, {"agents_completed": 2, "steps_completed": 4})
            with (output / "results.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["valid"], "true")
            self.assertEqual(rows[1]["valid"], "false")
            self.assertEqual(rows[1]["correct"], "false")
            self.assertEqual(rows[1]["cue_recovery"], "true")

        classification_calls = [
            call
            for call in gateway.calls
            if call[-1]["parts"][0]["text"] in {"Alpha Shirt", "Beta Radio"}
        ]
        self.assertEqual(len(classification_calls), 4)
        for call in classification_calls:
            self.assertIn(
                call[-1]["parts"][0]["text"], {"Alpha Shirt", "Beta Radio"}
            )
            self.assertNotIn(
                experiment.GOAL_RECALL_PROMPT,
                [item["parts"][0]["text"] for item in call],
            )

        # The summary agent's second classification sees only the summary exchange
        # plus the next product, not the initial goal or first product.
        summary_second = classification_calls[3]
        summary_texts = [item["parts"][0]["text"] for item in summary_second]
        self.assertEqual(summary_texts[-1], "Beta Radio")
        self.assertNotIn(experiment.GOAL_PROMPT, summary_texts)
        self.assertNotIn("Alpha Shirt", summary_texts)
        self.assertIn(experiment.SUMMARY_PROMPT, summary_texts)


if __name__ == "__main__":
    unittest.main()
