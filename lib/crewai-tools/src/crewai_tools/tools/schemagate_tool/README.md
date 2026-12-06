# SchemagateTool

## Description

`SchemagateTool` gives an agent SQL DDL for only the database tables a question needs, out of the
tables the caller may read. On a large database the agent sees a few relevant tables instead of the
whole schema, and tables the caller may not read are left out entirely.

Selection uses [schemagate](https://github.com/ashishsinha1602/schemagate) (Apache-2.0). It runs
offline, with BM25 and a small local embedder, and makes no model call. The tool does not run SQL:
pair it with a tool that does, such as `NL2SQLTool`.

The only input is the question. Who the agent is asking for (`subject`, `roles`) is set by your
application when it creates the tool, so the model cannot choose it.

## Installation

```shell
uv add 'crewai-tools[schemagate]'
```

## Environment Variables

- `SCHEMAGATE_DATABASE_URL` (optional): SQLAlchemy URL of the database, used when `database_url`
  is not passed. Use `demo` for a bundled sample schema.

## Example

```python
from crewai import Agent
from crewai_tools import SchemagateTool

schema_tool = SchemagateTool(
    database_url="postgresql+psycopg://reader:secret@db.example.com/app",
    restrict={"hr_compensation": ["payroll"]},  # table -> roles that may read it
    subject="okta:jdoe",
    roles=["finance"],
)

analyst = Agent(
    role="Data analyst",
    goal="Answer questions about the business with SQL",
    backstory="Writes SQL only against the tables the schema tool returns.",
    tools=[schema_tool],
)
```

To try it without a database, use `SchemagateTool(database_url="demo")`.

## Arguments

| Argument | Default | Meaning |
|---|---|---|
| `database_url` | `SCHEMAGATE_DATABASE_URL` | SQLAlchemy URL, or `demo` |
| `catalog` | built from `database_url` | A prebuilt `schemagate.Catalog` to select from |
| `subject` | none | Who the agent acts for, such as `okta:jdoe` |
| `roles` | `[]` | The caller's roles |
| `restrict` | `{}` | Table name to the roles that may read it |
| `top_k` | `6` | Tables to rank in; tables they join to are added on top |
| `max_columns` | `40` | Columns shown per table |

With no `subject` and no `roles`, only tables without a role restriction are visible. When nothing
is visible or nothing matches, the tool returns the same sentence, so a caller cannot tell a table
that does not exist from one they may not read.

This limits what the model sees. It is not a substitute for permissions in the database: connect
with a read-only login.
