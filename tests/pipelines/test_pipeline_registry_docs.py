"""Tests that all registered pipeline tasks and aliases are documented."""

import unittest

from transformers.pipelines import SUPPORTED_TASKS, TASK_ALIASES, get_supported_tasks


class PipelineRegistryDocsTest(unittest.TestCase):
    def test_all_tasks_in_get_supported_tasks(self):
        supported = get_supported_tasks()
        for task in SUPPORTED_TASKS:
            self.assertIn(task, supported, f"Task {task!r} missing from get_supported_tasks()")

    def test_all_aliases_resolve(self):
        for alias, canonical in TASK_ALIASES.items():
            self.assertIn(
                canonical, SUPPORTED_TASKS, f"Alias {alias!r} -> {canonical!r} but {canonical!r} not in SUPPORTED_TASKS"
            )

    def test_no_duplicate_tasks(self):
        tasks = list(SUPPORTED_TASKS.keys())
        self.assertEqual(len(tasks), len(set(tasks)), "Duplicate tasks in SUPPORTED_TASKS")

    def test_pipeline_docstring_mentions_all_tasks(self):
        from transformers.pipelines import pipeline

        docstring = pipeline.__doc__ or ""
        for task in SUPPORTED_TASKS:
            self.assertIn(
                task, docstring, f"Task {task!r} not mentioned in pipeline() docstring"
            )

    def test_pipeline_docstring_mentions_aliases(self):
        from transformers.pipelines import pipeline

        docstring = pipeline.__doc__ or ""
        for alias in TASK_ALIASES:
            self.assertIn(
                alias, docstring, f"Alias {alias!r} not mentioned in pipeline() docstring"
            )
