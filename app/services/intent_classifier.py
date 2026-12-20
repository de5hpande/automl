"""IntentClassifier: decides what kind of message the user sent, BEFORE any data tier runs.

    greeting  - hi, thanks, bye, "no, not now"           -> friendly reply
    help      - what can you do                          -> capabilities
    status    - progress / what changed / what is left   -> session summary
    concept   - general data question, no data needed    -> short answer
    off_topic - not about data at all                    -> polite redirect
    clean     - "clean it", or "yes" to the cleaning offer -> cleaning plan approval card
    prepare   - "prepare it for ML", "encode the columns"  -> ML preparation (recipe) approval card
    train     - "train a model", "which model is best"     -> training plan approval card
    data      - anything about THIS dataset              -> router -> tools / sql / sandbox

'clean' depends on the conversation ("yes" only means clean right after the offer),
so the LLM decides it from the recent messages, never a word list. For 'data' the LLM
also rewrites follow-ups ("now for city") into a standalone request (short-term memory).

Strategy pattern:
    KeywordIntentClassifier - offline stand-in for tests without an API key
    LLMIntentClassifier     - production: a tiny fast path for unmistakable greetings,
                              then the LLM (with the last reply as context) for everything else
"""

import re
from abc import ABC, abstractmethod
from enum import StrEnum

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.core.logger import get_logger
from app.llm.factory import LLMFactory
from app.llm.prompts.intent import (
    CLEAN_RULE_NO_OFFER,
    CLEAN_RULE_OFFER_OPEN,
    GREETING_EXTRA_NO_OFFER,
    INTENT_PROMPT,
)

logger = get_logger(__name__)


class Intent(StrEnum):
    GREETING = "greeting"
    HELP = "help"
    STATUS = "status"
    CONCEPT = "concept"
    OFF_TOPIC = "off_topic"
    CLEAN = "clean"
    PREPARE = "prepare"
    TRAIN = "train"
    DATA = "data"


class IntentDecision(BaseModel):
    """Classifier output. Also the structured-output schema the LLM fills."""

    intent: Intent = Field(description="What kind of message this is.")
    reply: str = Field(default="", description="Only for 'concept': a short plain answer. Empty otherwise.")
    standalone_query: str = Field(
        default="",
        description="Only for 'data': the message rewritten so it makes sense on its own, "
        "using the conversation (e.g. 'now for city' -> 'average sales per city').",
    )


class IntentClassifier(ABC):
    @abstractmethod
    def classify(
        self, message: str, data_summary: str = "", history: str = "", cleaning_offered: bool = False
    ) -> IntentDecision:
        """Return the message's intent.

        Args:
            history:          Recent messages before this one, oldest first (what was asked,
                              answered and offered) - for "yes" and follow-ups like "now for city".
            cleaning_offered: A cleaning offer is open right now. Then even short messages go
                              to the LLM ("ok" may mean "go ahead"), and it is told about the offer.
        """


class KeywordIntentClassifier(IntentClassifier):
    """Whole-message rules, so 'count rows per Financial Status' is NOT a status question.

    Args:
        offline: True = stand-in for tests without an API key, so it also knows a few
                 'clean' phrases. The LLM classifier uses offline=False as its fast path,
                 so 'clean' is always the LLM's decision in production.
    """

    RULES: list[tuple[str, Intent]] = [
        # No ok / yes / sure / great here: after an offer they mean "go ahead".
        (r"(hi+|hello+|hey+|namaste|good (morning|afternoon|evening)|thanks?( you)?|thank u|bye)", Intent.GREETING),
        (r"(help|what can you do|what do you do|how (does|do) (this|it|you) work)", Intent.HELP),
        (r"(status|what('?s| is) (the )?status( now)?|show (the )?progress|where are we|"
         r"what('?s| is) (left|remaining|pending)|what did you (do|change))", Intent.STATUS),
    ]
    OFFLINE_RULES: list[tuple[str, Intent]] = [
        (r"(clean( it| the data)?|do it|yes( please)?|go ahead|fix it|start cleaning)", Intent.CLEAN),
        (r"(prepare( it| the data)?( for (ml|machine learning|a model|modell?ing))?( anyway)?|make it model ready|"
         r"encode( the columns)?)", Intent.PREPARE),
        (r"(train( it| a model| the model| models)?|build a model|find the best model|start training)", Intent.TRAIN),
    ]

    def __init__(self, offline: bool = True) -> None:
        self._rules = self.RULES + (self.OFFLINE_RULES if offline else [])

    def classify(
        self, message: str, data_summary: str = "", history: str = "", cleaning_offered: bool = False
    ) -> IntentDecision:
        text = " ".join(message.lower().split()).rstrip("!.? ")
        for pattern, intent in self._rules:
            if re.fullmatch(pattern, text):
                return IntentDecision(intent=intent)
        return IntentDecision(intent=Intent.DATA)


class LLMIntentClassifier(IntentClassifier):
    """Fast path for unmistakable greetings / help / status (free), then one small LLM call.

    If the LLM call fails, the message is treated as 'data', i.e. the old behaviour.
    """

    def __init__(self, llm: BaseChatModel | None = None, fast_path: IntentClassifier | None = None) -> None:
        model = llm or LLMFactory().create()
        self._chain = INTENT_PROMPT | model.with_structured_output(IntentDecision)
        self._fast = fast_path or KeywordIntentClassifier(offline=False)

    def classify(
        self, message: str, data_summary: str = "", history: str = "", cleaning_offered: bool = False
    ) -> IntentDecision:
        if not cleaning_offered:
            quick = self._fast.classify(message, data_summary)
            if quick.intent != Intent.DATA:
                return quick
        try:
            return self._chain.invoke(
                {
                    "data": data_summary or "(no dataset uploaded yet)",
                    "history": history or "(no earlier messages)",
                    "clean_rule": CLEAN_RULE_OFFER_OPEN if cleaning_offered else CLEAN_RULE_NO_OFFER,
                    "greeting_extra": "" if cleaning_offered else GREETING_EXTRA_NO_OFFER,
                    "message": message,
                }
            )
        except Exception as exc:  # provider/network errors -> fall back to the data chain
            logger.warning("Intent check failed, treating message as data: %s", exc)
            return IntentDecision(intent=Intent.DATA)


# ----------------------------------------------------------------------
# Manual check:  python app/services/intent_classifier.py
#   The LLM section runs only when OPENAI_API_KEY is set.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    offer = "I've checked symbols.csv ... Say \"clean it\" and I'll show you the exact changes to approve."
    sql_answer = "Query returned 3 row(s)"
    # (message, assistant's last reply, expected)
    cases = [
        ("hi", "", "greeting"),
        ("what can you do?", "", "help"),
        ("what is status now", "", "status"),
        ("count rows per Financial Status", "", "data"),
        ("what is an outlier?", "", "concept"),
        ("who won the cricket match yesterday?", "", "off_topic"),
        ("yes", offer, "clean"),
        ("ok go ahead", offer, "clean"),
        ("no, not now", offer, "greeting"),
        ("average Round Lot Size per Listing Exchange", offer, "data"),
        ("yes", sql_answer, "not clean"),
        ("clean the data", sql_answer, "clean"),
        ("fill missing Market Category with 'Unknown'", offer, "data"),
        ("prepare the data for machine learning", "", "prepare"),
        ("encode the columns and handle the imbalance, I want to predict ETF", sql_answer, "prepare"),
        ("train a model", "", "train"),
        ("which algorithm works best for predicting Sales? compare them", "", "train"),
        ("train only random forest and xgboost", "", "train"),
    ]
    print("=== KeywordIntentClassifier (offline stand-in) ===")
    for message, _, _ in cases[:4]:
        print(f"  {message!r:<46} -> {KeywordIntentClassifier().classify(message).intent}")

    from app.core.config import get_settings

    if get_settings().openai_api_key is None:
        print("\n(LLMIntentClassifier skipped: OPENAI_API_KEY not set)")
        raise SystemExit(0)

    summary = 'symbols.csv: 8049 rows\n- "Symbol" (object)\n- "Financial Status" (object, 4666 missing)'
    llm = LLMIntentClassifier()
    print("\n=== LLMIntentClassifier (with conversation context) ===")
    for message, last, expected in cases:
        d = llm.classify(message, summary, history=f"Assistant: {last}" if last else "", cleaning_offered=last == offer)
        ok = d.intent != "clean" if expected == "not clean" else d.intent == expected
        context = "after offer" if last == offer else ("after SQL answer" if last else "")
        print(f"  {'OK ' if ok else 'BAD'} {message!r:<46} {context:<17} -> {d.intent}")

    # Short-term memory: follow-ups are rewritten into standalone requests.
    shop = 'SuperMarket.csv: 1000 rows\n- "Branch" (object)\n- "City" (object)\n- "Gender" (object)\n- "Sales" (float64)'
    history = (
        "User: average sales per branch\n"
        "Assistant: (sql) Average sales for each branch.\n"
        'SQL: SELECT "Branch", avg("Sales") AS avg_sales FROM data GROUP BY 1\n'
        "Result:\nBranch | avg_sales\nAlex | 312.4\nCairo | 319.9\nGiza | 337.1"
    )
    print("\n=== Follow-ups (standalone_query) ===")
    for message in ("now do the same for city", "plot that as a bar chart", "only for Female customers",
                    "how many rows are there?"):
        d = llm.classify(message, shop, history=history)
        print(f"  {message!r:<30} -> {d.intent}: {d.standalone_query!r}")
