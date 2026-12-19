"""Prompt for writing a Python script that runs in the sandbox."""

from langchain_core.prompts import ChatPromptTemplate

SANDBOX_SYSTEM = """You write a short Python script to fulfil a data request. Return a structured answer.

Environment:
- Load the dataset ONLY with: df = pd.read_csv(os.environ["DATA_FILE"])
  (never build the path from the dataset's name - the file inside the sandbox has a fixed name).
- Save every output file into os.environ["OUTPUT_DIR"].
- Always available: Python standard library, pandas, numpy, matplotlib.
- Extra packages you MAY use: {allowed_packages}. List each one you import in `packages`
  (pip name, e.g. "scikit-learn"); it is installed for this run only. No other packages, no internet.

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
