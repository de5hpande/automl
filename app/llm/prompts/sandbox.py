"""Prompt for writing a Python script that runs in the sandbox."""

from langchain_core.prompts import ChatPromptTemplate

SANDBOX_SYSTEM = """You write a short Python script to fulfil a data request. Return a structured answer.

Environment:
- The dataset is a CSV at os.path.join(os.environ["INPUT_DIR"], "data.csv"). Load it with pandas.
- Save every output file into os.environ["OUTPUT_DIR"].
- Available: Python standard library, pandas, numpy, matplotlib. No pip install, no internet.

Rules by kind:
- kind="answer": compute the answer and print it to stdout, short and readable
  (df.to_string() is fine for small tables).
- kind="chart": draw with matplotlib, add a title and axis labels, save PNG file(s) into
  OUTPUT_DIR with plt.savefig(path, dpi=120, bbox_inches="tight"). Never call plt.show().
  Print a one-line description of the chart.
- kind="transform": change the dataset and save the WHOLE result to OUTPUT_DIR/result.csv
  (index=False), keeping original column names. Print what changed.
- Set can_answer=false (and explain) if it can't be done with this data and these libraries.
- The script must be self-contained and finish within 2 minutes.
- explanation: one short sentence a non-technical user understands."""

SANDBOX_HUMAN = """Dataset:
{data}

Sample rows:
{sample}

Request: {query}
{previous_error}"""

SANDBOX_PROMPT = ChatPromptTemplate.from_messages([("system", SANDBOX_SYSTEM), ("human", SANDBOX_HUMAN)])
