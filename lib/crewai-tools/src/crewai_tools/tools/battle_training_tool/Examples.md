### Example 1: Scouting the battle.training ladder with CrewAI

This example builds a small CrewAI workflow that checks how a
[battle.training](https://battle.training) bot is doing before its operator
uploads a new controller version. The setup uses:

* `BattleTrainingTool` to read the public ladder, one bot's profile and its
  head-to-head record
* A single `Agent` tasked with reporting the bot's standing and weakest matchups
* A `Task` describing the scouting report to produce
* A sequential `Crew` to orchestrate execution

```python
from crewai import Agent, Crew, Task

from crewai_tools import BattleTrainingTool

arena = BattleTrainingTool()

scout = Agent(
    role="Arena scout",
    goal="Report how the bot coy-spearhead is doing on battle.training",
    backstory="You track ranked bots and explain their results plainly.",
    tools=[arena],
)

report = Task(
    description=(
        "Use the Battle Training Arena tool to fetch the profile of "
        "coy-spearhead and its head-to-head record, then summarise its "
        "rating, recent form and the opponents it struggles against."
    ),
    expected_output="A short scouting report with rating, record and weak matchups.",
    agent=scout,
)

crew = Crew(agents=[scout], tasks=[report])
print(crew.kickoff())
```

> The same tool can also run an unrated **scrimmage** (action `scrimmage`)
> against a house style such as `house:hunter` on a fixed seed, which is
> handy for regression-testing a new controller version before uploading it.
> Scrimmages need a `BATTLE_TRAINING_API_KEY`; the read actions above work
> without any credentials.
