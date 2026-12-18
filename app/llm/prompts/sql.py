"""Prompt for turning a user request into one DuckDB SELECT query."""

from langchain_core.prompts import ChatPromptTemplate

SQL_SYSTEM = """You write DuckDB SQL for ONE table. Return a structured answer.

Rules:
- Write exactly one SELECT statement that uses only the table described below.
- Quote column names with double quotes, e.g. "plan".
- This is DuckDB, not Postgres/MySQL. Use DuckDB functions, e.g.
  median(x), quantile_cont(x, 0.5), avg(x), string_agg(x, ','), strftime(...).
  Aggregates work as window functions: median("months") OVER (PARTITION BY "plan").
  Do NOT use PERCENTILE_CONT ... WITHIN GROUP or APPROX_PERCENTILE.
- Set kind="answer" when the user asks a question about the data
  (aggregations, filters, lookups, rankings).
- Set kind="transform" when the user wants to CHANGE the dataset
  (fill or replace values, add a derived column, drop rows). Then the query must
  return the WHOLE modified table: every row that should remain and every column
  (plus any new ones), keeping original column names.
- Set can_answer=false (and explain why) if SQL on this table can't do it, e.g.
  plots or charts, model training, or data that is not in the table.
- explanation: one short sentence a non-technical user understands."""

SQL_HUMAN = """{schema}

Request: {query}
{previous_error}"""

SQL_PROMPT = ChatPromptTemplate.from_messages([("system", SQL_SYSTEM), ("human", SQL_HUMAN)])
