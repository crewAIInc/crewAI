# Examples

```python
from crewai import Agent, Crew, Task
from crewai_tools import KimDoosiKoreaSearchTool, KimDoosiReadTool

researcher = Agent(
    role="Korea market researcher",
    goal="Find current Korean sources on a topic",
    backstory="You ground answers in Korean primary sources.",
    tools=[KimDoosiKoreaSearchTool(), KimDoosiReadTool()],
)

task = Task(
    description="Search Korean news for '{topic}' (free sample first), "
    "then read the top result.",
    expected_output="Summary with source URLs",
    agent=researcher,
)

Crew(agents=[researcher], tasks=[task]).kickoff(inputs={"topic": "업비트 상장"})
```
