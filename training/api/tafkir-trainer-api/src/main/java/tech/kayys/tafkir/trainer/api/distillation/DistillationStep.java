package tech.kayys.tafkir.trainer.api.distillation;

import java.util.Objects;

/**
 * Reusable single-batch distillation orchestration.
 *
 * <p>This class deliberately stops at objective evaluation. Backward,
 * optimizer updates, checkpointing, scheduling, and epoch lifecycle remain
 * responsibilities of the canonical trainer and compute integration.</p>
 */
public final class DistillationStep<I, L, T, S, LOSS> {
    private final TeacherExecutor<I, T> teacher;
    private final StudentExecutor<I, S> student;
    private final DistillationObjective<T, S, L, LOSS> objective;

    public DistillationStep(
            TeacherExecutor<I, T> teacher,
            StudentExecutor<I, S> student,
            DistillationObjective<T, S, L, LOSS> objective) {
        this.teacher = Objects.requireNonNull(teacher, "teacher executor must not be null");
        this.student = Objects.requireNonNull(student, "student executor must not be null");
        this.objective = Objects.requireNonNull(objective, "objective must not be null");
    }

    public DistillationStepResult<T, S, LOSS> execute(DistillationBatch<I, L> batch) {
        Objects.requireNonNull(batch, "batch must not be null");
        T teacherOutput = Objects.requireNonNull(
                teacher.infer(batch.inputs()), "teacher output must not be null");
        S studentOutput = Objects.requireNonNull(
                student.forward(batch.inputs()), "student output must not be null");
        LOSS loss = Objects.requireNonNull(
                objective.compute(teacherOutput, studentOutput, batch.supervisedTargets()),
                "distillation objective returned null");
        return new DistillationStepResult<>(
                new DistillationOutputs<>(teacherOutput, studentOutput),
                loss);
    }
}
