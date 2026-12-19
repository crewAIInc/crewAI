# {{name}} Flow

Welcome to the {{name}} Flow project, powered by [crewAI](https://crewai.com). This template is designed to help you set up a multi-agent AI system with ease, leveraging the powerful and flexible framework provided by crewAI. Our goal is to enable your agents to collaborate effectively on complex tasks, maximizing their collective intelligence and capabilities.

## Installation

Ensure you have Python >=3.10 <3.14 installed on your system. This project uses [UV](https://docs.astral.sh/uv/) for dependency management and package handling, offering a seamless setup and execution experience.

First, if you haven't already, install uv:

```bash
pip install uv
```

Next, navigate to your project directory and install the dependencies:

(Optional) Lock the dependencies and install them by using the CLI command:
```bash
crewai install
```

### Customizing

**Add your `OPENAI_API_KEY` into the `.env` file**

- Modify `src/{{folder_name}}/crews/content_crew/config/agents.yaml` to define your agents
- Modify `src/{{folder_name}}/crews/content_crew/config/tasks.yaml` to define your tasks
- Modify `src/{{folder_name}}/crews/content_crew/content_crew.py` to add your own logic, tools and specific args
- Modify `src/{{folder_name}}/main.py` to add custom inputs for your agents and tasks

## Running the Project

To kickstart your flow and begin execution, run this from the root folder of your project:

```bash
crewai run
```

This command initializes the {{name}} Flow as defined in your configuration.

This example, unmodified, will run a content creation flow on AI Agents and save the output to `output/post.md`.

To pick another topic, pass the flow's inputs as a JSON object:

```bash
crewai run --inputs '{"topic": "Quantum Computing"}'
```

## Understanding Your Flow

The {{name}} Flow orchestrates a content crew of AI agents, each with unique roles, goals, and tools. These agents collaborate on a series of tasks, defined in `src/{{folder_name}}/crews/content_crew/config/tasks.yaml`, leveraging their collective skills to achieve complex objectives. The `src/{{folder_name}}/crews/content_crew/config/agents.yaml` file outlines the capabilities and configurations of each agent in the crew.

## Support

For support, questions, or feedback regarding the {{name}} Flow or crewAI.

- Visit our [documentation](https://docs.crewai.com)
- Reach out to us through our [GitHub repository](https://github.com/joaomdmoura/crewai)
- [Join our Discord](https://discord.com/invite/X4JWnZnxPb)
- [Chat with our docs](https://chatg.pt/DWjSBZn)

Let's create wonders together with the power and simplicity of crewAI.
