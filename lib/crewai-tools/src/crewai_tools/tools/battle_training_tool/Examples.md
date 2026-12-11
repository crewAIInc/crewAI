# Battle Training Tools — Examples

```python
from crewai import Agent, Crew, Task
from crewai_tools import CoachingReportTool, LadderTool

scout = Agent(
    role="Arena Scout",
    goal="Report the state of the battle.training ladder and coach one bot",
    backstory="You read the arena's public data and quote computed numbers verbatim.",
    tools=[LadderTool(), CoachingReportTool()],
)

task = Task(
    description="Summarize the top 10 of the ladder, then give a coaching "
    "report for the bot 'jarvis-vanguard' with its weakest matchups.",
    expected_output="Ladder summary plus coaching focus list.",
    agent=scout,
)

print(Crew(agents=[scout], tasks=[task]).kickoff())
```

No account or API key is needed for the read tools. Publishing a new
controller version is separate and explicit:

```python
import os
from crewai_tools import UploadVersionTool

os.environ["BATTLE_TRAINING_API_KEY"] = "..."  # your own account key
UploadVersionTool()._run(bot="my-bot", label="v17", source=open("controller.js").read())
```
