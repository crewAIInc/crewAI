from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
from threading import Barrier, BrokenBarrierError
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

from crewai.agents.agent_executor import AgentExecutor
from crewai.agents.parser import AgentFinish
from crewai.utilities.training_handler import CrewTrainingHandler
import pytest


class InternalCrewTrainingHandler(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        self.temp_file.close()
        os.remove(self.temp_file.name)
        self.handler = CrewTrainingHandler(self.temp_file.name)

    def tearDown(self):
        if os.path.exists(self.temp_file.name):
            os.remove(self.temp_file.name)
        del self.handler

    def test_save_trained_data(self):
        agent_id = "agent1"
        trained_data = {"param1": 1, "param2": 2}
        self.handler.save_trained_data(agent_id, trained_data)

        data = self.handler.load()
        assert data[agent_id] == trained_data

    def test_append_existing_agent(self):
        agent_id = "agent1"
        initial_iteration = 0
        initial_data = {"param1": 1, "param2": 2}

        self.handler.append(initial_iteration, agent_id, initial_data)

        train_iteration = 1
        new_data = {"param3": 3, "param4": 4}
        self.handler.append(train_iteration, agent_id, new_data)

        data = self.handler.load()
        assert agent_id in data
        assert str(initial_iteration) in data[agent_id]
        assert str(train_iteration) in data[agent_id]
        assert data[agent_id][str(initial_iteration)] == initial_data
        assert data[agent_id][str(train_iteration)] == new_data

    def test_append_new_agent(self):
        train_iteration = 1
        agent_id = "agent2"
        new_data = {"param5": 5, "param6": 6}
        self.handler.append(train_iteration, agent_id, new_data)

        data = self.handler.load()
        assert data[agent_id][str(train_iteration)] == new_data

    def test_load_missing_file_does_not_acquire_lock(self):
        handler = CrewTrainingHandler(self.temp_file.name + ".missing.json")

        with patch(
            "crewai.utilities.file_handler.store_lock",
            side_effect=AssertionError("load() acquired lock for missing file"),
        ):
            assert handler.load() == {}

    def test_load_acquires_lock_for_zero_size_file(self):
        # Empty file mimics a concurrent save() mid-truncation (open "wb").
        open(self.temp_file.name, "w", encoding="utf-8").close()
        assert os.path.getsize(self.temp_file.name) == 0

        with patch(
            "crewai.utilities.file_handler.store_lock",
            side_effect=AssertionError("load() short-circuited on size 0"),
        ):
            with self.assertRaises(AssertionError):
                self.handler.load()


@pytest.mark.parametrize("second_write", ["append", "trained", "feedback"])
def test_concurrent_training_updates_keep_both_writes(
    tmp_path: Path, second_write: str
) -> None:
    path = str(tmp_path / "training.json")
    handler = CrewTrainingHandler(path)
    handler.initialize_file()
    both_read = Barrier(2)

    class CoordinatedHandler(CrewTrainingHandler):
        def load(self) -> dict[str, Any]:
            data = super().load()
            # Let both writers read the same revision if updates are unlocked.
            try:
                both_read.wait(timeout=1)
            except BrokenBarrierError:
                pass
            return data

    def write(index: int) -> None:
        writer = CoordinatedHandler(path)
        if index == 0 or second_write == "append":
            writer.append(index, "agent", {"result": index})
        elif second_write == "trained":
            writer.save_trained_data("other", {"result": index})
        else:
            executor = AgentExecutor.model_construct(
                agent=SimpleNamespace(id="other"),
                crew=SimpleNamespace(_train_iteration=1),
            )
            executor._handle_crew_training_output(
                AgentFinish(thought="", output="draft", text="draft"),
                human_feedback="revise",
            )

    with (
        patch("crewai.agents.agent_executor.TRAINING_DATA_FILE", path),
        patch("crewai.agents.agent_executor.CrewTrainingHandler", CoordinatedHandler),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        list(pool.map(write, [0, 1]))

    data = handler.load()
    assert data["agent"]["0"] == {"result": 0}
    if second_write == "append":
        assert data["agent"]["1"] == {"result": 1}
    elif second_write == "trained":
        assert data["other"] == {"result": 1}
    else:
        assert data["other"]["1"] == {
            "initial_output": "draft",
            "human_feedback": "revise",
        }
