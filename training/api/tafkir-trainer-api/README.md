This module contains the canonical trainer-facing contracts for the Gradle
first migration:

- `TrainerSession`
- `TrainerConfig`
- `TrainingListener`
- `TrainingSummary`

It also defines backend-neutral distillation contracts under
`tech.kayys.tafkir.trainer.api.distillation`:

- `DistillationBatch` keeps model inputs separate from optional supervised targets.
- `TeacherExecutor` and `StudentExecutor` make the two forward paths explicit.
- `DistillationObjective` accepts distinct teacher/student outputs and optional labels.
- `DistillationStep` composes one teacher forward, one student forward, and objective evaluation.
- `LogitsDistillationConfig` validates temperature and independently configured loss weights.

The API deliberately has no tensor or autograd dependency. Compute integrations
provide the actual objective implementation and must honor the teacher inference
contract (evaluation mode, no gradient recording, and no parameter updates).
The step evaluates a loss but does not perform backward or optimizer updates;
those remain integrated with the canonical trainer lifecycle rather than a
parallel training loop.
