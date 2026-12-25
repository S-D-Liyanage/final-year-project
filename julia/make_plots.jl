# make_plots.jl — regenerate all plots from the latest evidence folder
# Reads julia_final_epoch_history.csv, summary, per-class metrics, predictions.

using CSV, DataFrames, Plots, Statistics
gr()

# ==================================================================
# FIND LATEST RUN
# ==================================================================
folders = filter(f -> startswith(f, "julia_final_gpu_") && isdir(f), readdir("."))
isempty(folders) && error("No julia_final_gpu_* folders found.")
sort!(folders)
FOLDER = folders[end]
println("=" ^ 60)
println("Using folder: ", FOLDER)
println("=" ^ 60)

history   = CSV.read(joinpath(FOLDER, "julia_final_epoch_history.csv"), DataFrame)
summary   = CSV.read(joinpath(FOLDER, "julia_final_summary.csv"), DataFrame)
per_class = CSV.read(joinpath(FOLDER, "julia_final_per_class_metrics.csv"), DataFrame)
preds     = CSV.read(joinpath(FOLDER, "julia_final_predictions.csv"), DataFrame)

# ==================================================================
# EXTRACT SUMMARY VALUES
# ==================================================================
getval(m) = summary.value[findfirst(==(m), summary.metric)]
test_acc   = parse(Float64, string(getval("test_accuracy")))
best_epoch = parse(Int,     string(getval("best_epoch")))
initial_lr = parse(Float64, string(getval("learning_rate")))
batch_size = parse(Int,     string(getval("batch_size")))
actual_eps = parse(Int,     string(getval("actual_epochs")))

EMOTIONS  = per_class.emotion
precision = per_class.precision ./ 100
recall    = per_class.recall ./ 100
f1        = per_class.f1_score ./ 100

# Reconstruct confusion matrix
emotion_index = Dict(e => i for (i, e) in enumerate(EMOTIONS))
cm = zeros(Int, 7, 7)
for row in eachrow(preds)
    cm[emotion_index[row.true_label], emotion_index[row.pred_label]] += 1
end

epochs_range = history.epoch

# Moving average smoother
function smooth(y, w=3)
    n = length(y)
    out = similar(y, Float64)
    for i in 1:n
        lo = max(1, i - w ÷ 2)
        hi = min(n, i + w ÷ 2)
        out[i] = mean(y[lo:hi])
    end
    return out
end

println("Regenerating plots for run: $(actual_eps) epochs, test acc $(round(test_acc, digits=2))%")

# ==================================================================
# 1. LOSS CURVE
# ==================================================================
p1 = plot(epochs_range, history.train_loss,
    label="Train Loss", xlabel="Epoch", ylabel="Loss",
    title="Julia (GPU, thesis-aligned): Train vs Validation Loss",
    lw=2, marker=:circle, markersize=3, color=:blue)
plot!(p1, epochs_range, history.val_loss,
    label="Validation Loss", lw=2, marker=:square, markersize=3, color=:red)
plot!(p1, epochs_range, smooth(history.train_loss),
    label="Train (smoothed)", lw=2, linestyle=:dash, color=:lightblue)
vline!(p1, [best_epoch], label="Best epoch ($best_epoch)",
    linestyle=:dash, color=:green, lw=1.5)
savefig(p1, joinpath(FOLDER, "julia_final_loss_curve.png"))

# ==================================================================
# 2. ACCURACY CURVE
# ==================================================================
p2 = plot(epochs_range, history.train_acc .* 100,
    label="Train Accuracy", xlabel="Epoch", ylabel="Accuracy (%)",
    title="Julia (GPU, thesis-aligned): Train vs Validation Accuracy",
    lw=2, marker=:circle, markersize=3, color=:green, ylim=(0, 100))
plot!(p2, epochs_range, history.val_acc .* 100,
    label="Validation Accuracy", lw=2, marker=:square, markersize=3, color=:orange)
plot!(p2, epochs_range, smooth(history.val_acc .* 100),
    label="Val (smoothed)", lw=2, linestyle=:dash, color=:lightorange)
hline!(p2, [test_acc],
    label="Test Accuracy ($(round(test_acc, digits=2))%)",
    linestyle=:dash, color=:purple, lw=2)
vline!(p2, [best_epoch], label="Best epoch ($best_epoch)",
    linestyle=:dash, color=:gray, lw=1.2)
savefig(p2, joinpath(FOLDER, "julia_final_accuracy_curve.png"))

# ==================================================================
# 3. CONFUSION MATRIX
# ==================================================================
p3 = heatmap(EMOTIONS, EMOTIONS, cm,
    title="Julia (GPU): Confusion Matrix (Test Set)",
    xlabel="Predicted", ylabel="True",
    color=:blues, aspect_ratio=:equal)
savefig(p3, joinpath(FOLDER, "julia_final_confusion_matrix.png"))

# ==================================================================
# 4. NORMALIZED CONFUSION MATRIX
# ==================================================================
cm_norm = cm ./ sum(cm, dims=2)
p4 = heatmap(EMOTIONS, EMOTIONS, cm_norm,
    title="Julia (GPU): Normalized Confusion Matrix",
    xlabel="Predicted", ylabel="True",
    color=:viridis, aspect_ratio=:equal)
savefig(p4, joinpath(FOLDER, "julia_final_confusion_matrix_normalized.png"))

# ==================================================================
# 5. PER-CLASS METRICS
# ==================================================================
p5 = groupedbar(EMOTIONS,
    [precision .* 100, recall .* 100, f1 .* 100],
    label=["Precision" "Recall" "F1"],
    xlabel="Emotion", ylabel="Score (%)",
    title="Julia (GPU): Per-Class Performance",
    ylim=(0, 100), bar_width=0.8)
savefig(p5, joinpath(FOLDER, "julia_final_per_class_metrics.png"))

# ==================================================================
# 6. GPU MEMORY
# ==================================================================
p_mem = plot(epochs_range, history.gpu_mem_mib,
    label="GPU Memory", xlabel="Epoch", ylabel="MiB",
    title="GPU Memory Usage per Epoch",
    lw=2, color=:darkorange, marker=:circle, markersize=3)
hline!(p_mem, [1700], label="Hard limit (1700 MiB)",
    linestyle=:dash, color=:red, lw=1.5)
savefig(p_mem, joinpath(FOLDER, "julia_final_gpu_memory.png"))

# ==================================================================
# 7. EPOCH TIME
# ==================================================================
p_time = plot(epochs_range, history.epoch_time_s,
    label="Epoch Time", xlabel="Epoch", ylabel="Seconds",
    title="Training Time per Epoch",
    lw=2, color=:teal, marker=:square, markersize=3)
savefig(p_time, joinpath(FOLDER, "julia_final_epoch_time.png"))

# ==================================================================
# 8. DASHBOARD
# ==================================================================
p6 = plot(
    plot(epochs_range, history.train_loss, label="Train", xlabel="",
         ylabel="Loss", title="Loss", lw=2, color=:blue),
    plot!(epochs_range, history.val_loss, label="Val", lw=2, color=:red),
    plot(epochs_range, history.train_acc .* 100, label="Train", xlabel="",
         ylabel="Acc %", title="Accuracy", lw=2, color=:green),
    plot!(epochs_range, history.val_acc .* 100, label="Val", lw=2, color=:orange),
    p_mem,
    p3,
    layout=(3, 2), size=(1300, 1200),
    plot_title="Julia GPU (thesis-aligned) — Test Acc $(round(test_acc, digits=2))% | Best val @ epoch $best_epoch"
)
savefig(p6, joinpath(FOLDER, "julia_final_dashboard.png"))

# ==================================================================
# 9. THESIS COMPARISON BAR CHART
# ==================================================================
thesis_python_acc = 72.41
thesis_julia_acc  = 72.88
this_run_acc      = test_acc

p_compare = bar(
    ["Python\n(thesis)", "Julia\n(thesis)", "Julia\n(this run)"],
    [thesis_python_acc, thesis_julia_acc, this_run_acc],
    label="Test Accuracy (%)",
    title="Test Accuracy: Thesis vs This Run",
    ylabel="Accuracy (%)", ylim=(0, 100),
    color=[:steelblue :seagreen :darkorange]
)
savefig(p_compare, joinpath(FOLDER, "julia_final_thesis_comparison.png"))

println("\n✓ All plots regenerated in: ", FOLDER)
println("Files:")
for f in sort(readdir(FOLDER))
    if endswith(f, ".png")
        println("  ", f)
    end
end