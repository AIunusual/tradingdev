"""Read-only provider composition over integrity-checked saved research data."""

from typing import Literal

from tradingdev.adapters.reporting.drawdown_diagnostics import (
    DrawdownContributionDiagnostics,
)
from tradingdev.adapters.reporting.maverick_diagnostics import MaverickDiagnostics
from tradingdev.app.contracts.common import ContractModel, ErrorResponse
from tradingdev.app.trade_history_service import (
    HistoryReadError,
    LoadedHistoryRun,
    TradeHistoryService,
)
from tradingdev.domain.diagnostics import (
    DiagnosticContext,
    DiagnosticDataIdentity,
    DiagnosticProvider,
    DiagnosticResult,
)


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) else None


def diagnostic_context(loaded: LoadedHistoryRun, scope_id: str) -> DiagnosticContext:
    """Bind a provider's evidence to the saved run, scope and calculation settings."""
    scope = loaded.performance.scopes[scope_id]
    run = loaded.run
    execution_context = scope.metadata.get("execution_context")
    settings = execution_context if isinstance(execution_context, dict) else {}
    identity = DiagnosticDataIdentity(
        manifest_hash=loaded.performance.manifest_hash,
        dataset_id=_optional_string(run.get("dataset_id")),
        source_hash=_optional_string(run.get("source_hash")),
        config_hash=_optional_string(run.get("config_hash")),
        strategy_id=_optional_string(run.get("strategy_id")),
        mode=scope.mode,
        init_cash=loaded.observations.scopes[scope_id].init_cash
        if scope_id in loaded.observations.scopes
        else None,
        fees=_optional_float(settings.get("fees")),
        slippage=_optional_float(settings.get("slippage")),
        timeframe=settings.get("timeframe")
        if isinstance(settings.get("timeframe"), str)
        else None,
    )
    return DiagnosticContext(
        performance=scope,
        observations=loaded.observations.scopes.get(scope_id),
        run_id=run.get("run_id") if isinstance(run.get("run_id"), str) else None,
        scope=scope_id,
        data_identity=identity,
    )


class RunDiagnostics(ContractModel):
    success: Literal[True] = True
    run_id: str
    scope: str
    diagnostics: list[DiagnosticResult]


class DiagnosticService:
    def __init__(
        self,
        history: TradeHistoryService,
        providers: tuple[DiagnosticProvider, ...] | None = None,
    ) -> None:
        self.history = history
        self.providers = (
            providers
            if providers is not None
            else (MaverickDiagnostics(), DrawdownContributionDiagnostics())
        )

    def get(
        self, run_id: str, scope: str | None = None
    ) -> RunDiagnostics | ErrorResponse:
        try:
            loaded = self.history.load_run(run_id)
            scope_id = scope or loaded.performance.default_scope
            if scope_id not in loaded.performance.scopes:
                return ErrorResponse(
                    success=False,
                    code="unknown_history_scope",
                    error=f"Unknown scope: {scope_id}",
                )
            context = diagnostic_context(loaded, scope_id)
            return RunDiagnostics(
                run_id=run_id,
                scope=scope_id,
                diagnostics=self.diagnose(context),
            )
        except HistoryReadError as exc:
            return ErrorResponse(success=False, code=exc.code, error=str(exc))

    def diagnose(self, context: DiagnosticContext) -> list[DiagnosticResult]:
        return [provider.diagnose(context) for provider in self.providers]
