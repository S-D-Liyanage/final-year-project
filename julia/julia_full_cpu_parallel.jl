# julia_full_cpu_parallel.jl
# Complete Julia CPU training pipeline with SAFE parallelism.
# Produces: plots, confusion matrix, per-class metrics, weights/biases,
#           resource usage + thread report.
# Designed for: Intel i5 10th gen (4c/8t), 8GB RAM, no freezing.

using CSV, DataFrames, Flux, BSON, Random, Statistics, Printf
using MLUtils: DataLoader
using Plots
using Base.Threads
using LinearAlgebra

gr()

# ==================================================================
# 0. THREAD CONFIGURATION — SAFE FOR 8GB / 4-CORE LAPTOP
# ==================================================================
PHYSICAL_CORES = 4
JULIA_THREADS  = min(nthreads(), PHYSICAL_CORES)
BLAS_THREADS   = PHYSICAL_CORES

BLAS.set_num_threads(BLAS_THREADS)
Random.seed!(42)

println("=" ^ 60)
println("THREAD CONFIGURATION")
println("=" ^ 60)
println("Julia threads available : ", nthreads())
println("Julia threads in use    : ", JULIA_THREADS)
println("BLAS threads            : ", BLAS.get_num_threads())
if nthreads() == 1
    println("\n[WARNING] You launched with 1 thread.")
    println("Restart with:  julia --threads=4 julia_full_cpu_parallel.jl")
    println("Parallel sections will run sequentially.")
end
println("=" ^ 60)

# ==================================================================
# 1. OUTPUT FOLDER
# ==================================================================
const OUT = "julia_results"
isdir(OUT) || mkdir(OUT)

# ==================================================================
# 2. DATA LOADING — PARALLEL CSV PARSING
# ==================================================================
function load_data_parallel(csv_path::String, bson_path::String;
                            thread_count::Int = JULIA_THREADS)
    if isfile(bson_path)
        println("\nLoading $bson_path (fast path)...")
        BSON.@load bson_path X y train_idx val_idx test_idx
        return (
            X_train = X[:, :, :, train_idx], y_train = y[:, train_idx],
            X_val   = X[:, :, :, val_idx],   y_val   = y[:, val_idx],
            X_test  = X[:, :, :, test_idx],  y_test  = y[:, test_idx]
        )
    end

    println("\nParsing $csv_path (slow path, parallel)...")
    df = CSV.File(csv_path) |> DataFrame
    pixels_col  = df.pixels
    emotion_col = df.emotion
    usage_col   = df.Usage

    n = length(pixels_col)
    println("Total rows: $n")
    println("Parsing with $thread_count threads...")

    X = zeros(Float32, 48, 48, 1, n)
    y = zeros(Int32, n)

    t_start = time()
    Threads.@threads for i in 1:n
        parts = split(pixels_col[i], ' ')
        if length(parts) != 2304
            continue
        end
        local buf = Vector{Float32}(undef, 2304)
        @inbounds for j in 1:2304
            buf[j] = parse(Float32, parts[j])
        end
        @inbounds X[:, :, 1, i] = reshape(buf, 48, 48) ./ 255.0f0
        @inbounds y[i] = emotion_col[i]
    end
    t_parse = time() - t_start
    println("Parsing time (parallel): ", round(t_parse, digits=2), " s")

    y_onehot = Flux.onehotbatch(y, 0:6)

    println("Splitting by Usage column...")
    train_mask = usage_col .== "Training"
    val_mask   = usage_col .== "PublicTest"
    test_mask  = usage_col .== "PrivateTest"

    return (
        X_train = X[:, :, :, train_mask],    y_train = y_onehot[:, train_mask],
        X_val   = X[:, :, :, val_mask],      y_val   = y_onehot[:, val_mask],
        X_test  = X[:, :, :, test_mask],     y_test  = y_onehot[:, test_mask]
    )
end

# ==================================================================
# 3. MODEL — exact thesis architecture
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

loss_fn(m, x, y) = Flux.logitcrossentropy(m(x), y)

# ==================================================================
# 4. SETTINGS
# ==================================================================
LEARNING_RATE = 0.0005
BATCH_SIZE    = 32
EPOCHS        = 15
TRAIN_N       = 15000
VAL_N         = 3589

# ==================================================================
# 5. LOAD DATA
# ==================================================================
data = load_data_parallel("fer2013.csv", "fer_data.bson")

train_perm = randperm(size(data.X_train, 4))[1:min(TRAIN_N, size(data.X_train, 4))]
val_perm   = randperm(size(data.X_val,   4))[1:min(VAL_N,   size(data.X_val, 4))]

X_train = data.X_train[:, :, :, train_perm]; y_train = data.y_train[:, train_perm]
X_val   = data.X_val[:, :, :, val_perm];     y_val   = data.y_val[:, val_perm]
X_test  = data.X_test;                       y_test  = data.y_test

println("\n=== JULIA FINAL TRAINING (CPU, PARALLEL) ===")
println("LR=$LEARNING_RATE | Batch=$BATCH_SIZE | Epochs=$EPOCHS")
println("Train: $(size(X_train,4)) | Val: $(size(X_val,4)) | Test: $(size(X_test,4))")

GC.gc()
mem_before = Base.gc_live_bytes()

# ==================================================================
# 6. TRAINING — wrapped in a function to avoid soft-scope issues
# ==================================================================
function train_model(model, opt_state, train_loader, val_loader;
                     epochs::Int, lr::Float64)
    history = DataFrame(
        epoch = Int[], train_loss = Float64[], train_acc = Float64[],
        val_loss = Float64[], val_acc = Float64[], epoch_time_s = Float64[]
    )

    best_val_acc     = 0.0
    best_epoch       = 0
    best_model_state = nothing

    total_start = time()

    for epoch in 1:epochs
        t0 = time()
        for (xb, yb) in train_loader
            grads = Flux.gradient(m -> loss_fn(m, xb, yb), model)
            Flux.update!(opt_state, model, grads[1])
        end
        et = time() - t0

        tl = mean([loss_fn(model, xb, yb) for (xb, yb) in train_loader])
        ta = mean([mean(Flux.onecold(model(xb)) .== Flux.onecold(yb)) for (xb, yb) in train_loader])
        vl = mean([loss_fn(model, xb, yb) for (xb, yb) in val_loader])
        va = mean([mean(Flux.onecold(model(xb)) .== Flux.onecold(yb)) for (xb, yb) in val_loader])

        push!(history, (epoch, tl, ta, vl, va, et))
        @printf("Epoch %2d | train_loss=%.4f | train_acc=%.2f%% | val_loss=%.4f | val_acc=%.2f%% | %.1fs\n",
                epoch, tl, ta*100, vl, va*100, et)

        if va > best_val_acc
            best_val_acc     = va
            best_epoch       = epoch
            best_model_state = deepcopy(Flux.state(model))
        end
    end

    total_train_time = time() - total_start
    return history, best_val_acc, best_epoch, best_model_state, total_train_time
end

model     = build_model()
opt_state = Flux.setup(Adam(LEARNING_RATE), model)

train_loader = DataLoader((X_train, y_train); batchsize=BATCH_SIZE, shuffle=true)
val_loader   = DataLoader((X_val,   y_val);   batchsize=BATCH_SIZE)
test_loader  = DataLoader((X_test,  y_test);  batchsize=BATCH_SIZE)

history, best_val_acc, best_epoch, best_model_state, total_train_time =
    train_model(model, opt_state, train_loader, val_loader;
                epochs = EPOCHS, lr = LEARNING_RATE)

Flux.loadmodel!(model, best_model_state)

GC.gc()
mem_after = Base.gc_live_bytes()
mem_used_mb = (mem_after - mem_before) / 1e6

println("\nBest epoch: $best_epoch  |  val_acc = $(round(best_val_acc*100, digits=2))%")

# ==================================================================
# 7. TEST EVALUATION
# ==================================================================
println("\n=== TEST EVALUATION ===")
t0 = time()
test_loss = mean([loss_fn(model, xb, yb) for (xb, yb) in test_loader])
test_acc  = mean([mean(Flux.onecold(model(xb)) .== Flux.onecold(yb)) for (xb, yb) in test_loader])
test_time = time() - t0

t0 = time()
for (xb, _) in test_loader
    model(xb)
end
inf_total = time() - t0
inf_per_image_ms = (inf_total / size(X_test, 4)) * 1000

println("Test loss        : ", round(test_loss, digits=4))
println("Test accuracy    : ", round(test_acc*100, digits=2), "%")
println("Inference        : ", round(inf_per_image_ms, digits=2), " ms/image")

# ==================================================================
# 8. PARALLEL PREDICTION COLLECTION (evaluation only — safe)
# ==================================================================
function collect_predictions_parallel(model, X, y_onehot; bs::Int = BATCH_SIZE)
    n = size(X, 4)
    n_batches = cld(n, bs)
    y_true_all = Vector{Int}(undef, n)
    y_pred_all = Vector{Int}(undef, n)

    Threads.@threads for b in 1:n_batches
        lo = (b - 1) * bs + 1
        hi = min(b * bs, n)
        xb = X[:, :, :, lo:hi]
        yb = y_onehot[:, lo:hi]

        preds = Flux.onecold(model(xb))
        trues = Flux.onecold(yb)

        @inbounds y_true_all[lo:hi] = trues
        @inbounds y_pred_all[lo:hi] = preds
    end
    return y_true_all, y_pred_all
end

println("\nCollecting predictions (parallel, $(JULIA_THREADS) threads)...")
y_true, y_pred = collect_predictions_parallel(model, X_test, y_test)

y_true0 = y_true .- 1
y_pred0 = y_pred .- 1

cm = zeros(Int, 7, 7)
for (t, p) in zip(y_true0, y_pred0)
    cm[t+1, p+1] += 1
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
CSV.write(joinpath(OUT, "julia_per_class_metrics.csv"), metrics_df)

println("\nPer-class metrics:")
show(metrics_df; allrows=true)
println()

# ==================================================================
# 9. SAVE WEIGHTS AND BIASES
# ==================================================================
println("\nSaving model weights and biases...")

weight_dict = Dict{String, Any}()
bias_dict   = Dict{String, Any}()

layer_count = 0
for (name, param) in pairs(Flux.state(model))
    layer_count += 1
    key = "layer_$(layer_count)_$(replace(string(name), r"[^A-Za-z0-9_]" => "_"))"
    weight_dict[key] = Array(param)
end

dense_layers = filter(l -> l isa Dense, Flux.modules(model))
for (i, layer) in enumerate(dense_layers)
    weight_dict["dense$(i)_weight"] = Array(layer.weight)
    bias_dict["dense$(i)_bias"]     = Array(layer.bias)
end

BSON.@save joinpath(OUT, "julia_weights.bson") weight_dict
BSON.@save joinpath(OUT, "julia_biases.bson")  bias_dict
BSON.@save joinpath(OUT, "julia_model_full.bson") model

open(joinpath(OUT, "julia_architecture.txt"), "w") do io
    println(io, "=== JULIA MODEL ARCHITECTURE ===")
    println(io, "Total layers: $(length(Flux.modules(model)))")
    println(io, "Total parameters: $(sum(length, Flux.params(model)))")
    println(io)
    show(io, MIME"text/plain"(), model)
end

n_params = sum(length, Flux.params(model))
println("Total parameters: $n_params")

# ==================================================================
# 10. PLOTS
# ==================================================================
println("\nGenerating plots...")
epochs_range = history.epoch

p_loss = plot(epochs_range, history.train_loss,
    label="Train Loss", xlabel="Epoch", ylabel="Loss",
    title="Julia (CPU, threaded): Train vs Val Loss",
    lw=2, marker=:circle, markersize=3, color=:blue)
plot!(p_loss, epochs_range, history.val_loss,
    label="Validation Loss", lw=2, marker=:square, markersize=3, color=:red)
savefig(p_loss, joinpath(OUT, "julia_loss_curve.png"))

p_acc = plot(epochs_range, history.train_acc .* 100,
    label="Train Accuracy", xlabel="Epoch", ylabel="Accuracy (%)",
    title="Julia (CPU, threaded): Train vs Val Accuracy",
    lw=2, marker=:circle, markersize=3, color=:green)
plot!(p_acc, epochs_range, history.val_acc .* 100,
    label="Validation Accuracy", lw=2, marker=:square, markersize=3, color=:orange)
hline!(p_acc, [test_acc*100],
    label="Test Accuracy ($(round(test_acc*100, digits=2))%)",
    linestyle=:dash, color=:purple, lw=2)
savefig(p_acc, joinpath(OUT, "julia_accuracy_curve.png"))

p_cm = heatmap(EMOTIONS, EMOTIONS, cm,
    title="Julia (CPU): Confusion Matrix (Test Set)",
    xlabel="Predicted", ylabel="True",
    color=:blues, annotate=true, aspect_ratio=:equal)
savefig(p_cm, joinpath(OUT, "julia_confusion_matrix.png"))

cm_norm = cm ./ sum(cm, dims=2)
p_cm_norm = heatmap(EMOTIONS, EMOTIONS, cm_norm,
    title="Julia (CPU): Normalized Confusion Matrix",
    xlabel="Predicted", ylabel="True",
    color=:viridis, aspect_ratio=:equal)
savefig(p_cm_norm, joinpath(OUT, "julia_confusion_matrix_normalized.png"))

p_metrics = groupedbar(EMOTIONS,
    [precision .* 100, recall .* 100, f1 .* 100],
    label=["Precision" "Recall" "F1"],
    xlabel="Emotion", ylabel="Score (%)",
    title="Julia (CPU): Per-Class Performance",
    ylim=(0, 100), bar_width=0.8)
savefig(p_metrics, joinpath(OUT, "julia_per_class_metrics.png"))

p_dash = plot(
    plot(epochs_range, history.train_loss, label="Train", xlabel="Epoch",
         ylabel="Loss", title="Loss", lw=2, color=:blue),
    plot(epochs_range, history.val_loss, label="Val", xlabel="Epoch",
         ylabel="Loss", title="Val Loss", lw=2, color=:red),
    plot(epochs_range, history.train_acc .* 100, label="Train", xlabel="Epoch",
         ylabel="Acc %", title="Accuracy", lw=2, color=:green),
    plot!(epochs_range, history.val_acc .* 100, label="Val", lw=2, color=:orange),
    layout=(2, 2), size=(1100, 800),
    plot_title="Julia CPU Threaded Training — Dashboard"
)
savefig(p_dash, joinpath(OUT, "julia_dashboard.png"))

# ==================================================================
# 11. RESOURCE USAGE + THREAD REPORT
# ==================================================================
summary = DataFrame(
    metric = [
        "language", "device", "julia_threads", "blas_threads",
        "learning_rate", "batch_size", "epochs",
        "train_images", "val_images", "test_images",
        "best_epoch", "best_val_accuracy",
        "test_accuracy", "test_loss",
        "total_train_time_min", "avg_epoch_time_s",
        "inference_ms_per_image",
        "total_parameters", "peak_memory_mb"
    ],
    value = Any[
        "Julia (Flux.jl)", "CPU (threaded)",
        JULIA_THREADS, BLAS.get_num_threads(),
        LEARNING_RATE, BATCH_SIZE, EPOCHS,
        size(X_train, 4), size(X_val, 4), size(X_test, 4),
        best_epoch, round(best_val_acc*100, digits=2),
        round(test_acc*100, digits=2), round(test_loss, digits=4),
        round(total_train_time/60, digits=2),
        round(mean(history.epoch_time_s), digits=2),
        round(inf_per_image_ms, digits=2),
        n_params,
        round(mem_used_mb, digits=2)
    ]
)
CSV.write(joinpath(OUT, "julia_summary.csv"), summary)
CSV.write(joinpath(OUT, "julia_epoch_history.csv"), history)

println("\n=== FINAL SUMMARY ===")
for r in eachrow(summary)
    println(rpad(r.metric, 25), " : ", r.value)
end

println("\nAll outputs saved in $OUT/")