"""Everything the graph nodes need, injected in one object (easy to swap in tests)."""

from dataclasses import dataclass, field

from app.core.config import Settings, get_settings
from app.executors.chain import ExecutorChain
from app.executors.sandbox_executor import SandboxExecutor
from app.infrastructure.storage.base import DatasetStore
from app.preprocessing.builder import RecipeBuilder
from app.preprocessing.planner import RecipePlanner, RuleRecipePlanner
from app.preprocessing.store import RecipeStore
from app.services.cleaning_planner import CleaningPlanner, RuleCleaningPlanner
from app.services.intent_classifier import IntentClassifier, KeywordIntentClassifier
from app.services.profiling_service import ProfilingService
from app.tools.registry import ToolRegistry
from app.training.store import TrainingStore
from app.training.trainer import Trainer


@dataclass
class GraphDeps:
    store: DatasetStore
    registry: ToolRegistry
    chain: ExecutorChain
    sandbox: SandboxExecutor | None = None   # runs sandbox code after approval
    profiler: ProfilingService = field(default_factory=ProfilingService)
    cleaning_planner: CleaningPlanner = field(default_factory=RuleCleaningPlanner)
    intent_classifier: IntentClassifier = field(default_factory=KeywordIntentClassifier)  # hi / status / ... vs data
    recipe_planner: RecipePlanner = field(default_factory=RuleRecipePlanner)   # how to prepare columns for ML
    recipe_builder: RecipeBuilder = field(default_factory=RecipeBuilder)       # fits it (training rows only)
    recipe_store: RecipeStore | None = None                                    # saves prepared data (None: not saved)
    trainer: Trainer = field(default_factory=Trainer)                          # compares models, keeps the best
    training_store: TrainingStore | None = None                                # saves the model + results.json


def create_default_deps(settings: Settings | None = None) -> GraphDeps:
    """Production wiring: LLM router + tools -> SQL -> sandbox chain, local dataset store."""
    from app.executors.code_generator import LLMCodeGenerator
    from app.executors.sql_executor import SqlExecutor
    from app.executors.sql_generator import LLMSqlGenerator
    from app.executors.tier_router import LLMTierRouter
    from app.executors.tool_executor import ToolExecutor
    from app.executors.tool_planner import LLMToolPlanner
    from app.infrastructure.sandbox.factory import create_sandbox_backend
    from app.infrastructure.storage.local_store import LocalDatasetStore
    from app.services.intent_classifier import LLMIntentClassifier
    from app.tools.registry import tool_registry

    s = settings or get_settings()
    tool_registry.discover()
    sandbox = SandboxExecutor(LLMCodeGenerator(), create_sandbox_backend(s), timeout=s.sandbox_timeout_seconds)
    chain = ExecutorChain(
        [ToolExecutor(tool_registry, LLMToolPlanner()), SqlExecutor(LLMSqlGenerator()), sandbox],
        LLMTierRouter(tools=tool_registry.list_tools()),
    )
    return GraphDeps(
        store=LocalDatasetStore(s.data_dir),
        registry=tool_registry,
        chain=chain,
        sandbox=sandbox,
        intent_classifier=LLMIntentClassifier(),
        recipe_store=RecipeStore(s.data_dir),
        training_store=TrainingStore(s.data_dir),
    )
