"""Application workflow parity and safety, without model or network calls."""

import contextlib
import hashlib
import itertools
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tests.fakes import fake_model, fake_reranker
from tests.sqlite_fixture import SQLiteFixture
from video_search.models import RERANKERS
from video_search.search import _raw_logits
from yt_workflows.config import EvaluationRequest
from yt_workflows.evaluation import (
    REPORT_VERSION,
    description_coverage,
    metrics,
    run_evaluation,
    run_isolated_model,
    run_model,
    validate_output_paths,
)


class WorkflowTests(unittest.TestCase):
    def test_model_stdout_cannot_corrupt_json_worker_protocol(self):
        script = """
import runpy, sys, types
module = types.ModuleType('yt_workflows.evaluation')
def run_model(args, on_progress=None):
    print('external model diagnostic')
    return {'model': args.worker, 'status': 'completed'}
module.run_model = run_model
module.validate_output_paths = lambda *args: None
sys.modules['yt_workflows.evaluation'] = module
runpy.run_module('yt_workflows.eval_worker', run_name='__main__')
"""
        payload = {
            "request": asdict(EvaluationRequest()),
            "model": "minilm",
            "snapshot": "snapshot.jsonl",
            "target": "report.json",
        }
        result = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps(payload) + "\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        messages = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(
            messages,
            [{"type": "result", "result": {"model": "minilm", "status": "completed"}}],
        )
        self.assertIn("external model diagnostic", result.stderr)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self._cache_ids = itertools.count()
        self.db = self.root / "input.sqlite3"
        fixture = SQLiteFixture(self.db)
        fixture.db.execute("INSERT INTO channels VALUES('c','channel','url')")
        fixture.db.execute("INSERT INTO videos VALUES('v','c','title','')")
        fixture.db.execute(
            "INSERT INTO transcripts VALUES('v','vi','youtube','manual','','now')"
        )
        fixture.db.execute(
            "INSERT INTO transcript_parts VALUES('v','vi','youtube','manual',0,0,30,'nhà văn bác sĩ')"
        )
        fixture.db.commit()
        fixture.close()
        self.dataset = self.root / "queries.jsonl"
        self.dataset.write_text(
            json.dumps({"id": "q", "query": "nhà văn", "relevant": []}) + "\n"
        )
        self.request = EvaluationRequest(
            db=str(self.db),
            search_db=str(self.root / "cache.sqlite3"),
            dataset=str(self.dataset),
            output=str(self.root / "report.json"),
            models=("minilm", "e5-small"),
            max_windows=0,
        )

    def test_all_models_share_snapshot_and_reports_preserve_configuration(self):
        before = self.db.read_bytes()
        observed = []
        events = []

        def runner(request, model, snapshot, target, progress):
            observed.append(
                (model, hashlib.sha256(snapshot.read_bytes()).hexdigest(), request)
            )
            report = {"model": model, "metrics": {"positive_queries": 0}}
            target.write_text(json.dumps(report))
            return report

        report = run_evaluation(self.request, events.append, runner=runner)
        self.assertEqual([item[0] for item in observed], ["minilm", "e5-small"])
        self.assertEqual(len({item[1] for item in observed}), 1)
        self.assertTrue(all(item[2].max_windows == 0 for item in observed))
        self.assertFalse(report["sampled"])
        self.assertEqual(json.loads(Path(self.request.output).read_text()), report)
        self.assertEqual(self.db.read_bytes(), before)
        self.assertEqual(events[-1]["phase"], "evaluation_complete")
        snapshot = Path(self.request.output).with_suffix(".corpus.jsonl")
        windows = [json.loads(line) for line in snapshot.read_text().splitlines()]
        self.assertTrue(
            {"language", "source_mode", "transcript_config"} <= windows[0].keys()
        )
        with self.assertRaisesRegex(ValueError, "filters"):
            run_evaluation(
                replace(
                    self.request,
                    corpus_file=str(snapshot),
                    language="en",
                    output=str(self.root / "other.json"),
                ),
                runner=runner,
            )

    def test_reranker_choice_is_validated_and_forwarded_to_workers(self):
        self.assertEqual(self.request.reranker, "bge-m3")
        seen = []

        def runner(request, model, snapshot, target, progress):
            seen.append(asdict(request)["reranker"])
            report = {"model": model, "metrics": {"positive_queries": 0}}
            target.write_text(json.dumps(report))
            return report

        run_evaluation(replace(self.request, reranker="vi", rerank=True), runner=runner)
        self.assertEqual(seen, ["vi", "vi"])
        with self.assertRaisesRegex(ValueError, "reranker"):
            run_evaluation(replace(self.request, reranker="nope"), runner=runner)

    def test_output_hardlink_alias_is_rejected_before_any_write(self):
        target = self.root / "report-minilm.json"
        os.link(self.dataset, target)
        original = self.dataset.read_bytes()
        with self.assertRaisesRegex(ValueError, "read-only"):
            run_evaluation(self.request, runner=Mock())
        self.assertEqual(self.dataset.read_bytes(), original)
        self.assertFalse(Path(self.request.search_db).exists())
        self.assertFalse(Path(self.request.output).exists())

    def test_active_wal_and_sidecar_aliases_are_protected_before_analysis_writes(self):
        with contextlib.closing(sqlite3.connect(self.db)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("UPDATE channels SET title='committed in WAL'")
            connection.commit()
            wal = Path(str(self.db) + "-wal")
            self.assertTrue(wal.exists())
            before = wal.read_bytes()
            alias = self.root / "input-alias.sqlite3"
            alias.symlink_to(self.db)
            hardlink = self.root / "wal-alias.json"
            os.link(wal, hardlink)
            for target in (wal, hardlink):
                with (
                    self.subTest(target=target),
                    self.assertRaisesRegex(ValueError, "sidecar"),
                ):
                    run_evaluation(
                        replace(self.request, db=str(alias), output=str(target)),
                        runner=Mock(),
                    )
            self.assertEqual(wal.read_bytes(), before)
            self.assertEqual(
                connection.execute("SELECT title FROM channels").fetchall(),
                [("committed in WAL",)],
            )
            self.assertFalse(Path(self.request.search_db).exists())
            self.assertEqual(
                connection.execute("PRAGMA quick_check").fetchone()[0], "ok"
            )
            for suffix in ("-wal", "-shm", "-journal"):
                with self.assertRaises(ValueError):
                    validate_output_paths([alias], [str(alias) + suffix])
                with self.assertRaises(ValueError):
                    validate_output_paths(
                        [],
                        [
                            self.root / "cache.sqlite3",
                            self.root / ("cache.sqlite3" + suffix),
                        ],
                    )

    def test_symlink_caller_side_wal_sidecar_is_protected_before_analysis_writes(self):
        alias_dir = self.root / "links"
        alias_dir.mkdir()
        alias_db = alias_dir / "alias.sqlite3"
        alias_db.symlink_to(self.db)
        alias_wal = Path(str(alias_db) + "-wal")
        alias_wal.write_bytes(b"caller-sidecar")
        with self.assertRaisesRegex(ValueError, "sidecar"):
            run_evaluation(
                replace(self.request, db=str(alias_db), output=str(alias_wal)),
                runner=Mock(),
            )
        self.assertEqual(alias_wal.read_bytes(), b"caller-sidecar")
        real_cache = self.root / "real-cache.sqlite3"
        real_cache.touch()
        alias_cache = alias_dir / "cache-alias.sqlite3"
        alias_cache.symlink_to(real_cache)
        alias_cache_wal = Path(str(alias_cache) + "-wal")
        with self.assertRaisesRegex(ValueError, "sidecar"):
            run_evaluation(
                replace(
                    self.request,
                    search_db=str(alias_cache),
                    output=str(alias_cache_wal),
                ),
                runner=Mock(),
            )
        self.assertFalse(alias_cache_wal.exists())

    def test_isolated_runner_forwards_progress_without_mutating_environment(self):
        before = dict(os.environ)
        process = Mock()
        process.stdout = iter(
            [
                json.dumps(
                    {
                        "type": "progress",
                        "event": {"phase": "evaluation_queries", "completed": 10},
                    }
                )
                + "\n",
                json.dumps({"type": "result", "result": {"model": "minilm"}}) + "\n",
            ]
        )
        # A real TextIO is closable and iterable.
        import io

        process.stdout = io.StringIO("".join(process.stdout))
        process.stdin = io.StringIO()
        process.wait.return_value = 0
        process.poll.return_value = 0
        progress = []
        with patch(
            "yt_workflows.evaluation.subprocess.Popen", return_value=process
        ) as popen:
            report = run_isolated_model(
                replace(self.request, offline=True),
                "minilm",
                self.root / "snapshot",
                self.root / "model.json",
                progress.append,
            )
        self.assertEqual(report, {"model": "minilm"})
        self.assertEqual(progress[0]["completed"], 10)
        self.assertEqual(popen.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
        self.assertNotIn("start_new_session", popen.call_args.kwargs)
        self.assertEqual(dict(os.environ), before)

    def test_validation_checks_reranker_and_min_rerank_score(self):
        for bad_request in (
            replace(self.request, reranker=""),
            replace(self.request, reranker="unknown-reranker"),
            replace(self.request, rerank=False, min_rerank_score=0.5),
            replace(self.request, rerank=True, min_rerank_score=float("nan")),
            replace(self.request, rerank=True, min_rerank_score=float("inf")),
        ):
            with self.subTest(request=bad_request), self.assertRaises(ValueError):
                run_evaluation(bad_request, runner=Mock())

        observed = []

        def runner(request, model, snapshot, target, progress):
            observed.append((request.reranker, request.min_rerank_score))
            report = {"model": model, "metrics": {"positive_queries": 0}}
            target.write_text(json.dumps(report))
            return report

        valid_request = replace(
            self.request,
            models=("minilm",),
            rerank=True,
            reranker="bge-m3",
            min_rerank_score=0.25,
        )
        run_evaluation(valid_request, runner=runner)
        self.assertEqual(observed, [("bge-m3", 0.25)])

    def test_run_model_uses_resolved_reranker_and_min_rerank_score_in_report(self):
        snapshot = self.root / "snapshot.jsonl"
        snapshot.write_text(
            json.dumps(
                {
                    "video_id": "v",
                    "channel_id": "c",
                    "channel_title": "channel",
                    "title": "title",
                    "transcript_source": "youtube",
                    "source_mode": "manual",
                    "language": "vi",
                    "transcript_config": "",
                    "start": 0.0,
                    "end": 30.0,
                    "text": "nhà văn bác sĩ",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        fake_st = types.ModuleType("sentence_transformers")
        setattr(fake_st, "SentenceTransformer", Mock(return_value=fake_model()))
        reranker_loader = Mock(return_value=fake_reranker())
        setattr(fake_st, "CrossEncoder", reranker_loader)
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: False,
                reset_peak_memory_stats=lambda: None,
                max_memory_allocated=lambda: 0,
            )
        )
        output_path = self.root / "model-bge.json"
        args = SimpleNamespace(
            **asdict(
                replace(
                    self.request,
                    rerank=True,
                    reranker="bge-m3",
                    min_rerank_score=0.25,
                    corpus_file=str(snapshot),
                    output=str(output_path),
                )
            ),
            worker="minilm",
        )
        with (
            patch.dict(
                "sys.modules",
                {"sentence_transformers": fake_st, "torch": fake_torch},
            ),
            patch(
                "yt_workflows.evaluation.importlib.metadata.version",
                return_value="0.0.0",
            ),
        ):
            report = run_model(args)

        reranker_loader.assert_called_once_with(
            RERANKERS["bge-m3"],
            device="cpu",
            max_length=512,
            activation_fn=_raw_logits,
        )
        self.assertEqual(report["reranker"], RERANKERS["bge-m3"])
        self.assertEqual(report["min_rerank_score"], 0.25)
        saved = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["reranker"], RERANKERS["bge-m3"])
        self.assertEqual(saved["min_rerank_score"], 0.25)
        # fake_reranker assigns 0.0 to non-matching or small score; verify filtering ran
        # (with score 0.0 < 0.25, query returns empty predictions).
        self.assertEqual(report["queries"][0]["results"], [])

        # Without rerank, reranker and min_rerank_score are None in report.
        reranker_loader.reset_mock()
        output_no_rerank = self.root / "model-no-rerank.json"
        args_no_rerank = SimpleNamespace(
            **asdict(
                replace(
                    self.request,
                    rerank=False,
                    reranker="bge-m3",
                    min_rerank_score=None,
                    corpus_file=str(snapshot),
                    output=str(output_no_rerank),
                )
            ),
            worker="minilm",
        )
        with (
            patch.dict(
                "sys.modules",
                {"sentence_transformers": fake_st, "torch": fake_torch},
            ),
            patch(
                "yt_workflows.evaluation.importlib.metadata.version",
                return_value="0.0.0",
            ),
        ):
            report_no_rerank = run_model(args_no_rerank)
        reranker_loader.assert_not_called()
        self.assertIsNone(report_no_rerank["reranker"])
        self.assertIsNone(report_no_rerank["min_rerank_score"])

    def _run_ranking(self, windows, rows, **overrides):
        """Run the real engine/ranking path with doubles for model weights."""
        snapshot = self.root / "ranking-snapshot.jsonl"
        snapshot.write_text(
            "".join(json.dumps(w, ensure_ascii=False) + "\n" for w in windows),
            encoding="utf-8",
        )
        dataset = self.root / "ranking-queries.jsonl"
        dataset.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        model = fake_model()
        model.encode.side_effect = lambda texts, **kwargs: np.array(
            [[0.0, 1.0] if "mô tả B" in t else [1.0, 0.0] for t in texts],
            dtype=np.float32,
        )
        fake_st = types.ModuleType("sentence_transformers")
        setattr(fake_st, "SentenceTransformer", Mock(return_value=model))
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: False,
                reset_peak_memory_stats=lambda: None,
                max_memory_allocated=lambda: 0,
            )
        )
        args = SimpleNamespace(
            **asdict(
                replace(
                    self.request,
                    dataset=str(dataset),
                    corpus_file=str(snapshot),
                    output=str(self.root / "ranking-report.json"),
                    search_db=str(
                        self.root / f"ranking-{next(self._cache_ids)}.sqlite3"
                    ),
                    **overrides,
                )
            ),
            worker="minilm",
        )
        with (
            patch.dict(
                "sys.modules",
                {"sentence_transformers": fake_st, "torch": fake_torch},
            ),
            patch(
                "yt_workflows.evaluation.importlib.metadata.version",
                return_value="0.0.0",
            ),
        ):
            return run_model(args)

    @staticmethod
    def _window(video, start, description=None):
        item = {
            "video_id": video,
            "channel_id": "c",
            "channel_title": "channel",
            "title": "tiêu đề",
            "transcript_source": "youtube",
            "source_mode": "manual",
            "language": "vi",
            "transcript_config": "",
            "start": float(start),
            "end": float(start + 60),
            "text": "nhà văn bác sĩ",
        }
        if description is not None:
            item["description"] = description
        return item

    def test_evaluation_uses_production_multi_moment_corroboration_by_default(self):
        self.assertEqual(self.request.moments_per_video, 3)
        windows = [self._window("x", 0)] + [
            self._window("y", start) for start in (0, 120, 240)
        ]
        rows = [
            {
                "id": "q",
                "query": "nhà văn",
                "relevant": [
                    {
                        "video_id": "y",
                        "source": "youtube",
                        "start": 240.0,
                        "end": 300.0,
                    }
                ],
            }
        ]
        production = self._run_ranking(windows, rows)
        legacy = self._run_ranking(windows, rows, moments_per_video=1)
        found = production["queries"][0]["results"]
        self.assertEqual(
            [len(item["moments"]) for item in found], [3, 1], "y has 3 moments"
        )
        self.assertEqual([item["video_id"] for item in found], ["y", "x"])
        self.assertEqual(
            [item["video_id"] for item in legacy["queries"][0]["results"]],
            ["x", "y"],
        )
        self.assertEqual(production["ranking_path"]["moments_per_video"], 3)
        self.assertTrue(production["ranking_path"]["video_corroboration"])
        self.assertFalse(legacy["ranking_path"]["video_corroboration"])
        self.assertEqual(production["report_version"], REPORT_VERSION)
        refinement = production["ranking_path"]["focus_refinement"]
        self.assertEqual(refinement["status"], "not_measured")
        # The labeled moment is only the third shown moment of the first video.
        self.assertEqual(production["metrics"]["known_moment_hit@5"], 1.0)
        self.assertEqual(production["metrics"]["known_top_moment_hit@5"], 0.0)
        self.assertEqual(production["metrics"]["mrr@5"], 1.0)
        self.assertEqual(legacy["metrics"]["mrr@5"], 0.5)

    def test_evaluation_applies_description_prior_and_reports_missing_descriptions(
        self,
    ):
        rows = [{"id": "q", "query": "nhà văn", "relevant": []}]

        def top_scores(windows):
            report = self._run_ranking(windows, rows)
            return report, {
                item["video_id"]: item["score"]
                for item in report["queries"][0]["results"]
            }

        with_description, scored = top_scores(
            [
                self._window("a", 0, "mô tả A"),
                self._window("b", 0, "mô tả B"),
            ]
        )
        without_description, plain = top_scores(
            [self._window("a", 0, ""), self._window("b", 0, "")]
        )
        absent_field, _ = top_scores([self._window("a", 0), self._window("b", 0)])
        # Rank-based prior: best described video gets 0.25/61 over the baseline.
        self.assertAlmostEqual(scored["a"] - plain["a"], 0.25 / 61, places=5)
        self.assertAlmostEqual(scored["b"] - plain["b"], 0.25 / 62, places=5)
        self.assertEqual(
            with_description["ranking_path"]["description_prior"],
            {"status": "active", "videos": 2, "videos_with_description": 2},
        )
        self.assertEqual(
            without_description["ranking_path"]["description_prior"]["status"],
            "unavailable_all_descriptions_empty",
        )
        self.assertEqual(
            absent_field["ranking_path"]["description_prior"],
            {
                "status": "unavailable_snapshot_has_no_description_field",
                "videos": 2,
                "videos_with_description": 0,
            },
        )
        self.assertEqual(
            description_coverage(
                [self._window("a", 0, "mô tả A"), self._window("b", 0, "")]
            )["status"],
            "partial",
        )

    def test_run_evaluation_report_records_ranking_path_and_validates_moments(self):
        report = run_evaluation(
            replace(self.request, models=("minilm",)),
            runner=lambda request, model, snapshot, target, progress: {"model": model},
        )
        self.assertEqual(report["report_version"], REPORT_VERSION)
        self.assertEqual(report["ranking_path"]["moments_per_video"], 3)
        self.assertEqual(
            report["ranking_path"]["description_prior"]["status"],
            "unavailable_all_descriptions_empty",
        )
        with self.assertRaisesRegex(ValueError, "moments_per_video"):
            run_evaluation(replace(self.request, moments_per_video=0), runner=Mock())

    def test_metrics_count_every_shown_moment_for_known_moment_hit(self):
        gold = {"video_id": "v", "source": "youtube", "start": 100.0, "end": 130.0}
        result = {
            "video_id": "v",
            "transcript_source": "youtube",
            "start": 0.0,
            "end": 60.0,
            "moments": [
                {"start": 0.0, "end": 60.0},
                {"start": 90.0, "end": 150.0},
            ],
        }
        single = {k: v for k, v in result.items() if k != "moments"}
        row = {"relevant": [gold]}
        grouped = metrics([row], [[result]])
        flat = metrics([row], [[single]])
        self.assertEqual(grouped["known_moment_hit@5"], 1.0)
        self.assertEqual(grouped["known_top_moment_hit@5"], 0.0)
        self.assertEqual(flat["known_moment_hit@5"], 0.0)


if __name__ == "__main__":
    unittest.main()
