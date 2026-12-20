"""Prompt for deciding what kind of message the user sent (before any data tier runs)."""

from langchain_core.prompts import ChatPromptTemplate

INTENT_SYSTEM = """You classify ONE chat message sent to a data assistant.
The assistant cleans, analyses and models one uploaded dataset.
Use the recent conversation as context: short replies like "yes" answer the assistant's last message,
and follow-ups ("now for city", "plot that", "only for women") build on earlier requests.

Intents:
- greeting: hello, thanks, goodbye, small talk, or declining an offer ("no, not now").{greeting_extra}
- help: asks what the assistant can do or how to use it.
- status: asks about the session itself - progress, what was changed, what is left to do.
- concept: a general data / statistics / ML question that does NOT need this dataset
  (e.g. "what is an outlier?", "median or mean?"). Put a short plain answer in `reply`.
- off_topic: unrelated to data work (weather, sports, news, jokes, personal advice).
{clean_rule}
- prepare: the user wants the data made ready for machine learning / a model - encoding categories,
  handling outliers or class imbalance ("prepare it for ML", "encode the columns", "make it model ready",
  "prepare to predict Price").
- train: the user wants models trained, compared or the best model found for THIS data ("train a model",
  "which model is best", "compare algorithms", "which algorithm works best for predicting Sales?",
  "train only random forest", "build the model", "train again"). Asking which model or algorithm suits
  this dataset is train, not concept; only a general definition ("what is XGBoost?") is concept.
- data: anything about THIS dataset - questions, specific changes, charts, statistics.
  A specific change ("fill missing months with the median") is data, not clean.

Rules:
- A word that is also a column name means data: with a "Financial Status" column,
  "count rows per status" is data, not status.
- If unsure between data and anything else, choose data.
- Fill `reply` only for concept (max 4 short sentences); leave it empty otherwise.
- For data, fill `standalone_query`: rewrite the message into one complete request that makes sense
  without the conversation. Resolve "that", "it", "the same", "now for X" from the recent messages.
  Use exact column names. Do not add anything the user did not ask for.
  If the message already stands alone, copy it unchanged."""

INTENT_HUMAN = """Dataset:
{data}

Recent conversation (oldest first):
{history}

Message: {message}"""

# The 'clean' intent depends on whether the assistant just offered to clean the data.
CLEAN_RULE_OFFER_OPEN = """- clean: the user accepts the cleaning the assistant just offered ("yes", "ok", "sure", "do it",
  "go ahead") or asks to clean the data ("clean it", "clean the data", "fix the data")."""
CLEAN_RULE_NO_OFFER = """- clean: the user asks to clean or fix the data in general ("clean it", "clean the data",
  "please clean my data", "fix the data", "start cleaning")."""
GREETING_EXTRA_NO_OFFER = """
  A bare "yes", "ok" or "sure" is also greeting here, because nothing was offered."""

INTENT_PROMPT = ChatPromptTemplate.from_messages([("system", INTENT_SYSTEM), ("human", INTENT_HUMAN)])
