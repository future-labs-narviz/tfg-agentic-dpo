"""Callbacks de ``transformers.Trainer`` que emiten logs estructurados.

Los callbacks de transformers tienen acceso al ``TrainerState`` y al
``TrainerControl`` durante todo el ciclo de vida del entrenamiento. Aquí
implementamos un callback ligero que emite cada evento con structlog,
incluyendo el ``run_id`` y la modalidad para facilitar el cruce posterior
con los datasets y los checkpoints.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tfg_dpo.utils.logging import bind_logger, get_logger

if TYPE_CHECKING:
    from transformers import TrainerCallback, TrainerControl, TrainerState
    from transformers.training_args import TrainingArguments


def make_structured_callback(
    *,
    run_name: str,
    modality: str,
) -> TrainerCallback:
    """Crea una instancia configurada del callback estructurado.

    El import de transformers es perezoso para mantener el paquete core
    instalable sin extras de training.
    """
    from transformers import TrainerCallback as _BaseCallback  # noqa: PLC0415

    log = get_logger("tfg_dpo.training")
    bind_logger(run_name=run_name, modality=modality)

    class StructuredLoggingCallback(_BaseCallback):
        """Reescribe los logs del Trainer al formato structlog."""

        def on_train_begin(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            **kwargs: Any,
        ) -> None:
            log.info(
                "training.begin",
                num_train_epochs=args.num_train_epochs,
                per_device_batch_size=args.per_device_train_batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                learning_rate=args.learning_rate,
                output_dir=args.output_dir,
            )

        def on_log(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            logs: dict[str, float] | None = None,
            **kwargs: Any,
        ) -> None:
            if logs is None:
                return
            log.info("training.metrics", step=state.global_step, **logs)

        def on_save(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            **kwargs: Any,
        ) -> None:
            log.info("training.save", step=state.global_step)

        def on_evaluate(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            metrics: dict[str, float] | None = None,
            **kwargs: Any,
        ) -> None:
            if metrics is None:
                return
            log.info("training.eval", step=state.global_step, **metrics)

        def on_train_end(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            **kwargs: Any,
        ) -> None:
            log.info(
                "training.end",
                global_step=state.global_step,
                total_flos=getattr(state, "total_flos", None),
            )

    return StructuredLoggingCallback()
