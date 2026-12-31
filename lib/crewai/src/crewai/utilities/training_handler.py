from contextlib import AbstractContextManager
import os
from typing import Any

from crewai_core.lock_store import lock as store_lock

from crewai.utilities.file_handler import JSONHandler


def training_update_lock(file_path: str) -> AbstractContextManager[None]:
    """Serialize training updates across the load and save of the same file.

    Use a distinct name because JSONHandler takes its own non-reentrant file
    lock for each individual read and write.
    """
    return store_lock(f"training-update:{os.path.realpath(file_path)}")


class CrewTrainingHandler(JSONHandler):
    def save_trained_data(self, agent_id: str, trained_data: dict[str, Any]) -> None:
        """Save the trained data for a specific agent.

        Args:
            agent_id: The ID of the agent.
            trained_data: The trained data to be saved.
        """
        with training_update_lock(self.file_path):
            data = self.load()
            data[agent_id] = trained_data
            self.save(data)

    def append(self, train_iteration: int, agent_id: str, new_data: Any) -> None:
        """Append new training data for a specific agent and iteration.

        Args:
            train_iteration: The training iteration number.
            agent_id: The ID of the agent.
            new_data: The new training data to append.
        """
        with training_update_lock(self.file_path):
            data = self.load()
            data.setdefault(agent_id, {})[str(train_iteration)] = new_data
            self.save(data)

    def clear(self) -> None:
        """Clear the training data by removing the file or resetting its contents."""
        if os.path.exists(self.file_path):
            self.save({})
