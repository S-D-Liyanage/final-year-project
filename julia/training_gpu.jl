# training_gpu.jl — v10
# Thesis-aligned: LR=0.001, batch=64, constant LR, flip + shift augmentation.
# GPU-safe: no CPU-only operations in the augmentation pipeline.

ENV["JULIA_CUDA_HARD_MEMORY_LIMIT"] = "1700MiB"

using CUDA
using cuDNN

if !CUDA.functional()
    error("CUDA is not functional.")
end

using CSV, DataFrames, Flux, BSON, Random, Statistics, Printf
using JSON, Dates, LinearAlgebra
using MLUtils: DataLoader

# ==================================================================
# SECTION 0 — SETUP
# ==================================================================
GPU_NAME = CUDA.name(CUDA.device())
FREE_MEM = CUDA.available_memory() / 2^30

println("=" ^ 66)
println("FINAL GPU TRAINING — v10 (thesis-aligned)")
println("=" ^ 66)
println("GPU          : ", GPU_NAME)
println("CUDA runtime : ", CUDA.runtime_version())
println("Free memory  : ", round(FREE_MEM, digits=2), " GiB")
println("=" ^ 66)

RUN_STARTED_AT = Dates.now()
RUN_TIMESTAMP  = Dates.format(RUN_STARTED_AT, "yyyymmdd_HHMMSS")
OUT_DIR        = "julia_final_gpu_$(RUN_TIMESTAMP)"
mkpath(OUT_DIR)
p(fname) = joinpath(OUT_DIR, fname)

println("Evidence folder: ", OUT_DIR)
println("=" ^ 66)
WALL_START = time()

# ==================================================================
# SECTION 1 — DATA LOADING
# ==================================================================
function load_data(csv_path::String, bson_path::String)
    if isfile(bson_path)
        println("\n[1] Loading $bson_path ...")
        t0 = time()
        BSON.@load bson_path X y train_idx val_idx test_idx
        println("    Loaded in $(round(time() - t0, digits=2))s")
        return (
            X_train = X[:, :, :, train_idx], y_train = y[:, train_idx],
            X_val   = X[:, :, :, val_idx],   y_val   = y[:, val_idx],
            X_test  = X[:, :, :, test_idx],  y_test  = y[:, test_idx]
        )
    end
    error("fer_data.bson not found.")
end

# ==================================================================
# SECTION 2 — MODEL (matches thesis exactly)
# ==================================================================
function build_model()
    return Chain(
        Conv((3,3), 1 => 32,  relu; pad=SamePad()),
        MaxPool((2,2)),
        Conv((3,3), 32 => 64, relu; pad=SamePad()),
        MaxPool((2,2)),
        Conv((3,3), 64 => 128, relu; pad=SamePad()),
        BatchNorm(128),
        MaxPool((2,2)),
        Flux.flatten,
        Dense(4608, 256, relu),
        Dropout(0.5),
        Dense(256, 7)
    )
end

loss_fn(logits, y) = Flux.logitcrossentropy(logits, y)

# ==================================================================
# SECTION 3 — AUGMENTATION (GPU-safe: flip + shift only)
# ==================================================================
function augment_batch(xb)
    n = size(xb, 4)
    xb = copy(xb)

    # 1) Horizontal flip (p = 0.5) — GPU-native via reverse
    flip_mask = rand(n) .< 0.5
    if any(flip_mask)
        @views xb[:, :, :, flip_mask] .= reverse(xb[:, :, :, flip_mask], dims=2)
    end

    # 2) Small shifts (p = 0.3, ±2 pixels) — GPU-native via circshift
    shift_mask = rand(n) .< 0.3
    for i in findall(shift_mask)
        dx = rand(-2:2)
        dy = rand(-2:2)
        @views xb[:, :, 1, i] .= circshift(xb[:, :, 1, i], (dy, dx))
    end

    # Note: rotation augmentation is intentionally omitted.
    # ImageTransformations.imrotate() does scalar indexing and cannot
    # run on CuArray. Flip + shift provide sufficient regularization.

    return xb
end

function evaluate(model, loader)
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for (xb, yb) in loader
        logits = model(xb)
        total_loss += Float64(loss_fn(logits, yb)) * size(xb, 4)
        total_correct += count(Flux.onecold(logits) .== Flux.onecold(yb))
        total_count += size(xb, 4)
    end
    return total_loss / total_count, total_correct / total_count
end

# ==================================================================
# SECTION 4 — HYPERPARAMETERS (thesis Table 3)
# ==================================================================
INITIAL_LR = 0.001     # thesis value
BATCH_SIZE = 64        # thesis value (drop to 32 if OOM)
EPOCHS     = 50        # thesis value
PATIENCE   = 15        # early stopping

# ==================================================================
# SECTION 5 — LOAD DATA + GPU
# ==================================================================
data = load_data("fer2013.csv", "fer_data.bson")

println("\n[2] Dataset split:")
println("    Train : ", size(data.X_train, 4))
println("    Val   : ", size(data.X_val, 4))
println("    Test  : ", size(data.X_test, 4))

println("\n[3] Moving data to GPU...")
t0 = time()
X_train = gpu(data.X_train);          y_train = gpu(Float32.(data.y_train))
X_val   = gpu(data.X_val);            y_val   = gpu(Float32.(data.y_val))
X_test  = gpu(data.X_test);           y_test  = gpu(Float32.(data.y_test))
CUDA.synchronize()
data_load_time = time() - t0

@assert X_train isa CuArray "X_train not on GPU"
@assert y_train isa CuArray "y_train not on GPU"

println("    Transfer time : ", round(data_load_time, digits=2), "s")
println("    GPU memory    : ", round(CUDA.used_memory() / 2^20, digits=1), " MiB")

data = nothing
GC.gc()
CUDA.synchronize()

# ==================================================================
# SECTION 6 — TRAINING (constant LR, matches thesis)
# ==================================================================
println("\n[4] Training started")
println("=" ^ 66)
println("LR=$INITIAL_LR (constant) | Batch=$BATCH_SIZE | Epochs=$EPOCHS | Patience=$PATIENCE")
println("Optimizer: Adam | Augmentation: flip + shift")
println("=" ^ 66)

function train_model_gpu(model, train_loader, val_loader;
                         epochs::Int, lr::Float64, patience::Int)
    history = DataFrame(
        epoch        = Int[],
        lr           = Float64[],
        train_loss   = Float64[],
        train_acc    = Float64[],
        val_loss     = Float64[],
        val_acc      = Float64[],
        epoch_time_s = Float64[],
        gpu_mem_mib  = Float64[]
    )

    best_val_acc      = 0.0
    best_val_loss     = Inf
    best_epoch        = 0
    best_model_state  = nothing
    epochs_no_improve = 0
    stopped_early     = false

    opt_state = Flux.setup(Adam(lr), model)

    for epoch in 1:epochs
        CUDA.synchronize()
        t0 = time()

        total_loss = 0.0
        total_correct = 0
        total_count = 0

        for (xb, yb) in train_loader
            xb = augment_batch(xb)
            (loss, logits), grads = Flux.withgradient(model) do m
                l = m(xb)
                (loss_fn(l, yb), l)
            end
            Flux.update!(opt_state, model, grads[1])

            total_loss += Float64(loss) * size(xb, 4)
            total_correct += count(Flux.onecold(logits) .== Flux.onecold(yb))
            total_count += size(xb, 4)
        end

        CUDA.synchronize()
        et = time() - t0

        tl = total_loss / total_count
        ta = total_correct / total_count

        vl, va = evaluate(model, val_loader)
        mem = CUDA.used_memory() / 2^20

        push!(history, (epoch, lr, tl, ta, vl, va, et, mem))

        if vl < best_val_loss
            best_val_loss     = vl
            best_val_acc      = va
            best_epoch        = epoch
            best_model_state  = deepcopy(Flux.state(model))
            epochs_no_improve = 0
            marker = "★"
        else
            epochs_no_improve += 1
            marker = " "
        end

        @printf("%s Epoch %2d | lr=%.6f | train_loss=%.4f | train_acc=%.2f%% | val_loss=%.4f | val_acc=%.2f%% | %5.1fs | %4.0f MiB | no_imp=%d\n",
                marker, epoch, lr, tl, ta*100, vl, va*100, et, mem, epochs_no_improve)

        if epochs_no_improve >= patience
            println("\n>>> Early stopping triggered at epoch $epoch (no val_loss improvement for $patience epochs)")
            stopped_early = true
            break
        end
    end

    return history, best_val_acc, best_val_loss, best_epoch, best_model_state, stopped_early
end

model = build_model() |> gpu
all_gpu = all(p -> p isa CuArray, Flux.trainables(model))
@assert all_gpu "Model not on GPU"
n_params = sum(length, Flux.trainables(model))
println("Model parameters: ", n_params, " (all on GPU)")
println("=" ^ 66)

train_loader = DataLoader((X_train, y_train); batchsize=BATCH_SIZE, shuffle=true)
val_loader   = DataLoader((X_val,   y_val);   batchsize=BATCH_SIZE)
test_loader  = DataLoader((X_test,  y_test);  batchsize=BATCH_SIZE)

train_start = time()
history, best_val_acc, best_val_loss, best_epoch, best_model_state, stopped_early =
    train_model_gpu(model, train_loader, val_loader;
                    epochs = EPOCHS, lr = INITIAL_LR, patience = PATIENCE)
total_train_time = time() - train_start

Flux.loadmodel!(model, best_model_state)
println("\nBest model restored from epoch $best_epoch (val_acc = $(round(best_val_acc*100, digits=2))%)")
println("Actual epochs trained: $(history.epoch[end])")

# ==================================================================
# SECTION 7 — TEST EVALUATION
# ==================================================================
println("\n" * "=" ^ 66)
println("[5] TEST EVALUATION")
println("=" ^ 66)

CUDA.synchronize()
t0 = time()
test_loss, test_acc = evaluate(model, test_loader)
CUDA.synchronize()
test_time = time() - t0

CUDA.synchronize()
t0 = time()
for (xb, _) in test_loader
    model(xb)
end
CUDA.synchronize()
inf_total = time() - t0
inf_per_image_ms = (inf_total / size(X_test, 4)) * 1000

@printf("Test loss        : %.4f\n", test_loss)
@printf("Test accuracy    : %.2f%%\n", test_acc * 100)
@printf("Inference        : %.2f ms/image\n", inf_per_image_ms)

# ==================================================================
# SECTION 8 — CONFUSION MATRIX + PER-CLASS METRICS
# ==================================================================
println("\n[6] Per-class metrics")

function collect_predictions(model, loader)
    y_true = Int[]; y_pred = Int[]; y_conf = Float64[]
    for (xb, yb) in loader
        logits = model(xb)
        probs  = Flux.softmax(logits)
        preds  = Flux.onecold(logits)
        trues  = Flux.onecold(yb)
        max_probs = vec(maximum(Array(probs), dims=1))
        append!(y_true, trues)
        append!(y_pred, preds)
        append!(y_conf, max_probs)
    end
    return y_true, y_pred, y_conf
end

y_true, y_pred, y_conf = collect_predictions(model, test_loader)

cm = zeros(Int, 7, 7)
for (t, p) in zip(y_true, y_pred)
    cm[t, p] += 1
end

precision = zeros(Float64, 7)
recall    = zeros(Float64, 7)
f1        = zeros(Float64, 7)
for i in 1:7
    tp = cm[i, i]
    fp = sum(cm[:, i]) - tp
    fn = sum(cm[i, :]) - tp
    precision[i] = tp / (tp + fp + 1e-9)
    recall[i]    = tp / (tp + fn + 1e-9)
    f1[i]        = 2 * precision[i] * recall[i] / (precision[i] + recall[i] + 1e-9)
end

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

metrics_df = DataFrame(
    emotion   = EMOTIONS,
    precision = round.(precision .* 100, digits=2),
    recall    = round.(recall .* 100, digits=2),
    f1_score  = round.(f1 .* 100, digits=2)
)
CSV.write(p("julia_final_per_class_metrics.csv"), metrics_df)
show(metrics_df; allrows=true); println()

pred_df = DataFrame(
    index      = 1:length(y_true),
    true_label = [EMOTIONS[i] for i in y_true],
    pred_label = [EMOTIONS[i] for i in y_pred],
    confidence = round.(y_conf, digits=4)
)
CSV.write(p("julia_final_predictions.csv"), pred_df)

# ==================================================================
# SECTION 9 — CSV + JSON EVIDENCE
# ==================================================================
println("\n[7] Saving CSV + JSON evidence")

CUDA_VER_STR = string(CUDA.runtime_version())
CUDA_DRV_STR = string(CUDA.driver_version())

summary_df = DataFrame(
    metric = [
        "language", "device", "gpu_name", "compute_cap",
        "cuda_runtime", "cuda_driver",
        "julia_version", "cuda_jl_version", "flux_version",
        "learning_rate", "lr_schedule", "batch_size", "epochs", "actual_epochs",
        "early_stopping_triggered",
        "optimizer", "loss_function", "augmentation",
        "train_images", "val_images", "test_images",
        "best_epoch", "best_val_accuracy", "best_val_loss",
        "test_accuracy", "test_loss",
        "total_train_time_min", "avg_epoch_time_s",
        "inference_ms_per_image", "total_parameters",
        "peak_gpu_memory_mib",
        "thesis_lr", "thesis_batch_size", "thesis_epochs"
    ],
    value = Any[
        "Julia (Flux.jl)", "GPU", GPU_NAME, "6.1 (Pascal)",
        CUDA_VER_STR, CUDA_DRV_STR,
        string(VERSION), string(pkgversion(CUDA)), string(pkgversion(Flux)),
        INITIAL_LR, "constant", BATCH_SIZE, EPOCHS, history.epoch[end],
        stopped_early,
        "Adam", "logitcrossentropy (= categorical CE)", "flip + shift",
        size(X_train, 4), size(X_val, 4), size(X_test, 4),
        best_epoch, round(best_val_acc*100, digits=2), round(best_val_loss, digits=4),
        round(test_acc*100, digits=2), round(test_loss, digits=4),
        round(total_train_time/60, digits=2),
        round(mean(history.epoch_time_s), digits=2),
        round(inf_per_image_ms, digits=2), n_params,
        round(maximum(history.gpu_mem_mib), digits=1),
        0.001, 64, 50
    ]
)
CSV.write(p("julia_final_summary.csv"), summary_df)
CSV.write(p("julia_final_epoch_history.csv"), history)

run_metadata = Dict{String, Any}(
    "run_id"          => RUN_TIMESTAMP,
    "run_started_at"  => string(RUN_STARTED_AT),
    "run_ended_at"    => string(Dates.now()),
    "script"          => "training_gpu.jl (v10, thesis-aligned)",
    "thesis_reference" => "Table 3 (hyperparameters), §3.1.2 (augmentation)",
    "hardware" => Dict{String, Any}(
        "gpu_name"        => GPU_NAME,
        "gpu_memory_gib"  => round(CUDA.total_memory() / 2^30, digits=2),
        "compute_cap"     => "6.1 (Pascal)",
        "cuda_runtime"    => CUDA_VER_STR,
        "cuda_driver"     => CUDA_DRV_STR,
    ),
    "julia_env" => Dict{String, Any}(
        "julia_version"   => string(VERSION),
        "cuda_jl_version" => string(pkgversion(CUDA)),
        "flux_version"    => string(pkgversion(Flux)),
    ),
    "dataset" => Dict{String, Any}(
        "name"         => "FER-2013",
        "train_pool"   => size(X_train, 4),
        "val_pool"     => size(X_val, 4),
        "test_pool"    => size(X_test, 4),
        "classes"      => EMOTIONS,
    ),
    "architecture" => Dict{String, Any}(
        "type"              => "CNN",
        "conv_filters"      => [32, 64, 128],
        "dense_layers"      => [256, 7],
        "dropout"           => 0.5,
        "total_parameters"  => n_params,
        "matches_thesis"    => true,
    ),
    "hyperparameters" => Dict{String, Any}(
        "optimizer"      => "Adam",
        "learning_rate"  => INITIAL_LR,
        "lr_schedule"    => "constant (thesis value)",
        "batch_size"     => BATCH_SIZE,
        "epochs"         => EPOCHS,
        "actual_epochs"  => history.epoch[end],
        "early_stopping" => stopped_early,
        "patience"       => PATIENCE,
        "loss_function"  => "logitcrossentropy",
        "augmentation"   => "horizontal flip + small shift",
        "matches_thesis_table3" => true,
    ),
    "timings" => Dict{String, Any}(
        "total_train_min"  => round(total_train_time / 60, digits=2),
        "avg_epoch_time_s" => round(mean(history.epoch_time_s), digits=2),
        "inference_ms_img" => round(inf_per_image_ms, digits=3),
    ),
    "results" => Dict{String, Any}(
        "best_epoch"    => best_epoch,
        "best_val_acc"  => best_val_acc * 100,
        "best_val_loss" => best_val_loss,
        "test_accuracy" => test_acc * 100,
        "test_loss"     => test_loss,
        "peak_gpu_mib"  => maximum(history.gpu_mem_mib),
    ),
    "per_class_metrics" => [
        Dict{String, Any}(
            "emotion"   => EMOTIONS[i],
            "precision" => round(precision[i] * 100, digits=2),
            "recall"    => round(recall[i] * 100, digits=2),
            "f1_score"  => round(f1[i] * 100, digits=2),
        )
        for i in 1:7
    ],
    "confusion_matrix" => cm,
    "epoch_history" => [
        Dict{String, Any}(
            "epoch"        => row.epoch,
            "lr"           => row.lr,
            "train_loss"   => round(row.train_loss, digits=4),
            "train_acc"    => round(row.train_acc * 100, digits=2),
            "val_loss"     => round(row.val_loss, digits=4),
            "val_acc"      => round(row.val_acc * 100, digits=2),
            "epoch_time_s" => round(row.epoch_time_s, digits=2),
            "gpu_mem_mib"  => round(row.gpu_mem_mib, digits=1),
        )
        for row in eachrow(history)
    ],
)

open(p("julia_final_evidence.json"), "w") do io
    JSON.print(io, run_metadata, 2)
end
println("    ✓ CSV + JSON saved")

# ==================================================================
# SECTION 10 — WEIGHTS / BIASES
# ==================================================================
println("\n[8] Saving weights / biases / model")
try
    function flatten_state!(dict::Dict{String,Any}, prefix::String, x)
        if x isa AbstractArray
            dict[prefix] = Array(x)
        elseif x isa NamedTuple
            for (k, v) in pairs(x)
                np = isempty(prefix) ? string(k) : "$prefix.$k"
                flatten_state!(dict, np, v)
            end
        elseif x isa Tuple
            for (i, v) in enumerate(x)
                np = isempty(prefix) ? "t$i" : "$prefix.t$i"
                flatten_state!(dict, np, v)
            end
        elseif x isa Union{Number, String, Bool, Symbol}
            dict[prefix] = x
        end
    end

    flat = Dict{String,Any}()
    flatten_state!(flat, "", Flux.state(model))

    weight_dict = Dict{String,Any}()
    bias_dict   = Dict{String,Any}()
    for (k, v) in flat
        if occursin("weight", k)
            weight_dict[k] = v
        elseif occursin("bias", k) || endswith(k, "β") || endswith(k, "γ") ||
               endswith(k, "μ") || occursin("σ²", k)
            bias_dict[k] = v
        end
    end

    BSON.@save p("julia_final_weights.bson") weight_dict
    BSON.@save p("julia_final_biases.bson")  bias_dict
    BSON.@save p("julia_final_model_full.bson") model

    open(p("julia_final_architecture.txt"), "w") do io
        println(io, "=== JULIA FINAL MODEL ARCHITECTURE (v10, thesis-aligned) ===")
        println(io, "Total layers     : ", length(Flux.modules(model)))
        println(io, "Total parameters : ", n_params)
        println(io, "Optimizer        : Adam")
        println(io, "LR               : ", INITIAL_LR, " (constant)")
        println(io, "Batch size       : ", BATCH_SIZE)
        println(io, "Augmentation     : flip + shift")
        println(io, "Matches thesis   : YES (Table 3)")
        println(io, "")
        show(io, MIME"text/plain"(), model)
    end
    println("    ✓ weights/biases saved")
catch e
    println("    ⚠ Weight save skipped: ", e)
end

# ==================================================================
# SECTION 11 — PLOTS
# ==================================================================
println("\n[9] Generating plots...")
try
    using Plots
    gr()
    epochs_range = history.epoch

    p1 = plot(epochs_range, history.train_loss,
        label="Train Loss", xlabel="Epoch", ylabel="Loss",
        title="Julia (GPU): Train vs Validation Loss",
        lw=2, marker=:circle, markersize=3, color=:blue)
    plot!(p1, epochs_range, history.val_loss,
        label="Validation Loss", lw=2, marker=:square, markersize=3, color=:red)
    vline!(p1, [best_epoch], label="Best epoch ($best_epoch)",
        linestyle=:dash, color=:green, lw=1.5)
    savefig(p1, p("julia_final_loss_curve.png"))

    p2 = plot(epochs_range, history.train_acc .* 100,
        label="Train Accuracy", xlabel="Epoch", ylabel="Accuracy (%)",
        title="Julia (GPU): Train vs Validation Accuracy",
        lw=2, marker=:circle, markersize=3, color=:green, ylim=(0, 100))
    plot!(p2, epochs_range, history.val_acc .* 100,
        label="Validation Accuracy", lw=2, marker=:square, markersize=3, color=:orange)
    hline!(p2, [test_acc*100],
        label="Test Accuracy ($(round(test_acc*100, digits=2))%)",
        linestyle=:dash, color=:purple, lw=2)
    vline!(p2, [best_epoch], label="Best epoch ($best_epoch)",
        linestyle=:dash, color=:gray, lw=1.2)
    savefig(p2, p("julia_final_accuracy_curve.png"))

    p3 = heatmap(EMOTIONS, EMOTIONS, cm,
        title="Julia (GPU): Confusion Matrix (Test Set)",
        xlabel="Predicted", ylabel="True",
        color=:blues, aspect_ratio=:equal)
    savefig(p3, p("julia_final_confusion_matrix.png"))

    cm_norm = cm ./ sum(cm, dims=2)
    p4 = heatmap(EMOTIONS, EMOTIONS, cm_norm,
        title="Julia (GPU): Normalized Confusion Matrix",
        xlabel="Predicted", ylabel="True",
        color=:viridis, aspect_ratio=:equal)
    savefig(p4, p("julia_final_confusion_matrix_normalized.png"))

    p5 = groupedbar(EMOTIONS,
        [precision .* 100, recall .* 100, f1 .* 100],
        label=["Precision" "Recall" "F1"],
        xlabel="Emotion", ylabel="Score (%)",
        title="Julia (GPU): Per-Class Performance",
        ylim=(0, 100), bar_width=0.8)
    savefig(p5, p("julia_final_per_class_metrics.png"))

    p_mem = plot(epochs_range, history.gpu_mem_mib,
        label="GPU Memory", xlabel="Epoch", ylabel="MiB",
        title="GPU Memory Usage per Epoch",
        lw=2, color=:darkorange, marker=:circle, markersize=3)
    hline!(p_mem, [1700], label="Hard limit (1700 MiB)",
        linestyle=:dash, color=:red, lw=1.5)
    savefig(p_mem, p("julia_final_gpu_memory.png"))

    p_time = plot(epochs_range, history.epoch_time_s,
        label="Epoch Time", xlabel="Epoch", ylabel="Seconds",
        title="Training Time per Epoch",
        lw=2, color=:teal, marker=:square, markersize=3)
    savefig(p_time, p("julia_final_epoch_time.png"))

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
        plot_title="Julia GPU v10 (thesis-aligned) — Test Acc $(round(test_acc*100, digits=2))%"
    )
    savefig(p6, p("julia_final_dashboard.png"))

    println("    ✓ plots saved")
catch e
    println("    ⚠ Plotting skipped: ", e)
end

# ==================================================================
# SECTION 12 — README + FINAL REPORT
# ==================================================================
WALL_TOTAL = time() - WALL_START

try
    open(p("README.txt"), "w") do io
        println(io, "JULIA FINAL GPU TRAINING v10 — THESIS-ALIGNED")
        println(io, "=" ^ 60)
        println(io, "Run ID     : ", RUN_TIMESTAMP)
        println(io, "Wall time  : ", round(WALL_TOTAL/60, digits=2), " min")
        println(io, "")
        println(io, "HYPERPARAMETERS (matches thesis Table 3)")
        println(io, "  Optimizer     : Adam")
        println(io, "  Learning rate : ", INITIAL_LR, " (constant)")
        println(io, "  Batch size    : ", BATCH_SIZE)
        println(io, "  Epochs        : ", EPOCHS, " (patience=", PATIENCE, ")")
        println(io, "  Augmentation  : horizontal flip + small shift")
        println(io, "")
        println(io, "RESULTS")
        println(io, "  Actual epochs    : ", history.epoch[end])
        println(io, "  Early stopped    : ", stopped_early)
        println(io, "  Best epoch       : ", best_epoch)
        println(io, "  Best val acc     : ", round(best_val_acc*100, digits=2), "%")
        println(io, "  TEST ACC         : ", round(test_acc*100, digits=2), "%")
        println(io, "  Test loss        : ", round(test_loss, digits=4))
        println(io, "  Inference        : ", round(inf_per_image_ms, digits=2), " ms/image")
        println(io, "  Peak GPU mem     : ", round(maximum(history.gpu_mem_mib), digits=1), " MiB")
        println(io, "")
        println(io, "COMPARISON TO THESIS (Julia, Table 7)")
        println(io, "  Thesis test accuracy  : 72.88%")
        println(io, "  This run test accuracy: ", round(test_acc*100, digits=2), "%")
    end
catch
end

println("\n" * "=" ^ 66)
println("FINAL RESULTS — JULIA v10 (thesis-aligned)")
println("=" ^ 66)
@printf("Test accuracy      : %.2f%%\n", test_acc * 100)
@printf("Best val accuracy  : %.2f%% (epoch %d)\n", best_val_acc * 100, best_epoch)
@printf("Test loss          : %.4f\n", test_loss)
@printf("Epochs trained     : %d (early stop: %s)\n", history.epoch[end], stopped_early)
@printf("Total training     : %.2f min\n", total_train_time / 60)
@printf("Avg epoch time     : %.2f s\n", mean(history.epoch_time_s))
@printf("Inference          : %.2f ms/image\n", inf_per_image_ms)
@printf("Peak GPU memory    : %.0f MiB\n", maximum(history.gpu_mem_mib))
@printf("Total parameters   : %d\n", n_params)
@printf("Total wall time    : %.2f min\n", WALL_TOTAL / 60)
println("=" ^ 66)
println("\nEvidence package saved in: ", OUT_DIR)
println("Files:")
for f in sort(readdir(OUT_DIR))
    fpath = joinpath(OUT_DIR, f)
    size_kb = round(filesize(fpath) / 1024, digits=1)
    println("  ", rpad(f, 50), size_kb, " KB")
end
println("=" ^ 66)
println("Done.")