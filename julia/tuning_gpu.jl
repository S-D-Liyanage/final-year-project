# tuning_gpu.jl
# Hyperparameter tuning on GPU — optimized for NVIDIA MX230 (2 GB VRAM, sm_61)
# Architecture: exact thesis architecture (FER-2013, 48x48x1)
# All outputs saved to a timestamped evidence folder.

# ==================================================================
# CRITICAL: Load CUDA and cuDNN BEFORE Flux so MLDataDevices detects the GPU
# ==================================================================
using CUDA
using cuDNN

if !CUDA.functional()
    error("CUDA is not functional. Cannot proceed with GPU training.")
end

using CSV, DataFrames, Flux, BSON, Random, Statistics, Printf
using JSON, Dates, LinearAlgebra
using MLUtils: DataLoader

# ==================================================================
# 0. GPU SANITY CHECK + MEMORY CONFIGURATION
# ==================================================================
GPU_NAME = CUDA.name(CUDA.device())
FREE_MEM = CUDA.available_memory() / 2^30

println("=" ^ 62)
println("GPU TUNING — NVIDIA MX230 OPTIMIZED")
println("=" ^ 62)
println("GPU          : ", GPU_NAME)
println("CUDA runtime : ", CUDA.runtime_version())
println("Free memory  : ", round(FREE_MEM, digits=2), " GiB")
println("=" ^ 62)

# Hard memory cap — leave VRAM headroom for the desktop
ENV["JULIA_CUDA_HARD_MEMORY_LIMIT"] = "1700MiB"

# ==================================================================
# 0b. EVIDENCE FOLDER (timestamped)
# ==================================================================
RUN_STARTED_AT  = Dates.now()
RUN_TIMESTAMP   = Dates.format(RUN_STARTED_AT, "yyyymmdd_HHMMSS")
OUT_DIR         = "tuning_gpu_$(RUN_TIMESTAMP)"

mkpath(OUT_DIR)
println("Evidence folder: ", OUT_DIR)
println("=" ^ 62)

p(fname) = joinpath(OUT_DIR, fname)

# Metadata container — Dict{String, Any} so we can assign any type later
run_metadata = Dict{String, Any}(
    "run_id"         => RUN_TIMESTAMP,
    "run_started_at" => string(RUN_STARTED_AT),
    "script"         => "tuning_gpu.jl",
    "purpose"        => "GPU hyperparameter tuning for FER-2013 CNN on NVIDIA MX230",
    "output_dir"     => OUT_DIR,
    "hardware" => Dict{String, Any}(
        "gpu_name"       => GPU_NAME,
        "gpu_memory_gib" => round(CUDA.total_memory() / 2^30, digits=2),
        "gpu_free_gib"   => round(FREE_MEM, digits=2),
        "compute_cap"    => "6.1 (Pascal)",
        "cuda_runtime"   => string(CUDA.runtime_version()),
        "cuda_driver"    => string(CUDA.driver_version()),
    ),
    "julia_env" => Dict{String, Any}(
        "julia_version"   => string(VERSION),
        "cuda_jl_version" => string(pkgversion(CUDA)),
        "flux_version"    => string(pkgversion(Flux)),
        "nthreads"        => Threads.nthreads(),
        "blas_threads"    => LinearAlgebra.BLAS.get_num_threads(),
    ),
    "dataset" => Dict{String, Any}(
        "name"         => "FER-2013",
        "total_images" => 35887,
        "train_pool"   => 28709,
        "val_pool"     => 3589,
        "test_pool"    => 3589,
        "subset_used"  => nothing,
    ),
    "hyperparameters" => Dict{String, Any}(
        "learning_rates" => nothing,
        "batch_sizes"    => nothing,
        "tune_epochs"    => nothing,
    ),
    "results"     => nothing,
    "summary"     => nothing,
    "best_config" => nothing,
)

# ==================================================================
# 1. DATA LOADING
# ==================================================================
function load_data(csv_path::String, bson_path::String)
    if isfile(bson_path)
        println("\nLoading $bson_path (fast path)...")
        BSON.@load bson_path X y train_idx val_idx test_idx
        return (
            X_train = X[:, :, :, train_idx], y_train = y[:, train_idx],
            X_val   = X[:, :, :, val_idx],   y_val   = y[:, val_idx],
            X_test  = X[:, :, :, test_idx],  y_test  = y[:, test_idx]
        )
    end

    println("\nBSON not found — parsing $csv_path (slow path)...")
    df = CSV.File(csv_path) |> DataFrame

    pixels_col  = df.pixels
    emotion_col = df.emotion
    usage_col   = df.Usage

    n = length(pixels_col)
    X = zeros(Float32, 48, 48, 1, n)
    y = zeros(Int32, n)

    buf = Vector{Float32}(undef, 2304)
    @inbounds for i in 1:n
        parts = split(pixels_col[i], ' ')
        for j in 1:2304
            buf[j] = parse(Float32, parts[j])
        end
        X[:, :, 1, i] = reshape(buf, 48, 48) ./ 255.0f0
        y[i] = emotion_col[i]
    end

    y_onehot = Flux.onehotbatch(y, 0:6)

    train_mask = usage_col .== "Training"
    val_mask   = usage_col .== "PublicTest"
    test_mask  = usage_col .== "PrivateTest"

    return (
        X_train = X[:, :, :, train_mask], y_train = y_onehot[:, train_mask],
        X_val   = X[:, :, :, val_mask],   y_val   = y_onehot[:, val_mask],
        X_test  = X[:, :, :, test_mask],  y_test  = y_onehot[:, test_mask]
    )
end

# ==================================================================
# 2. MODEL — exact thesis architecture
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
# 3. LOAD DATA + SUBSET + MOVE TO GPU
# ==================================================================
data = load_data("fer2013.csv", "fer_data.bson")

TRAIN_N = 15000
VAL_N   = 3589

Random.seed!(42)
train_perm = randperm(size(data.X_train, 4))[1:min(TRAIN_N, size(data.X_train, 4))]
val_perm   = randperm(size(data.X_val,   4))[1:min(VAL_N,   size(data.X_val, 4))]

println("\nMoving data to GPU...")
X_train = gpu(data.X_train[:, :, :, train_perm])
X_val   = gpu(data.X_val[:, :, :, val_perm])

# Densify OneHotMatrix → Matrix{Float32} before moving to GPU.
# Flux's onehotbatch returns a OneHotMatrix; gpu() on it gives a OneHotArray
# wrapper, not a plain CuArray, which would fail the assertion below.
y_train = gpu(Float32.(data.y_train[:, train_perm]))
y_val   = gpu(Float32.(data.y_val[:, val_perm]))

# CRITICAL CHECK — verify data is actually on the GPU
@assert X_train isa CuArray "X_train is on CPU, not GPU!"
@assert y_train isa CuArray "y_train is on CPU, not GPU!"
@assert X_val   isa CuArray "X_val is on CPU, not GPU!"
@assert y_val   isa CuArray "y_val is on CPU, not GPU!"

println("  ✔ X_train is on GPU: ", typeof(X_train))
println("  ✔ y_train is on GPU: ", typeof(y_train))
println("  ✔ X_val   is on GPU: ", typeof(X_val))
println("  ✔ y_val   is on GPU: ", typeof(y_val))

data = nothing
GC.gc()
CUDA.synchronize()

println("GPU memory after data load: ", round(CUDA.used_memory() / 2^20, digits=1), " MiB")
println("  Train subset : ", size(X_train, 4), " images")
println("  Val subset   : ", size(X_val, 4), " images")

# ==================================================================
# 4. GRID DEFINITION
# ==================================================================
learning_rates = [0.0005, 0.001, 0.005]
batch_sizes    = [16, 32]
TUNE_EPOCHS    = 12

run_metadata["dataset"]["subset_used"]            = TRAIN_N
run_metadata["hyperparameters"]["learning_rates"] = learning_rates
run_metadata["hyperparameters"]["batch_sizes"]    = batch_sizes
run_metadata["hyperparameters"]["tune_epochs"]    = TUNE_EPOCHS

results = DataFrame(
    lr           = Float64[],
    batch        = Int[],
    epoch        = Int[],
    train_loss   = Float64[],
    val_loss     = Float64[],
    val_acc      = Float64[],
    epoch_time_s = Float64[],
    gpu_mem_mib  = Float64[]
)

function evaluate_loader(model, loader)
    tl = mean([loss_fn(model, xb, yb) for (xb, yb) in loader])
    ta = mean([mean(Flux.onecold(model(xb)) .== Flux.onecold(yb)) for (xb, yb) in loader])
    return tl, ta
end

# ==================================================================
# 5. GRID SEARCH
# ==================================================================
for lr in learning_rates
    for bs in batch_sizes
        println("\n" * "=" ^ 62)
        @printf("CONFIG  LR=%.4f  |  Batch=%d\n", lr, bs)
        println("=" ^ 62)

        model     = build_model() |> gpu
        opt_state = Flux.setup(Adam(lr), model)

        # Verify model params are on GPU
        all_gpu = all(p -> p isa CuArray, Flux.trainables(model))
        println("  Model params on GPU? ", all_gpu)
        @assert all_gpu "Model is on CPU, not GPU!"

        train_loader = DataLoader((X_train, y_train); batchsize=bs, shuffle=true)
        val_loader   = DataLoader((X_val,   y_val);   batchsize=bs)

        for epoch in 1:TUNE_EPOCHS
            CUDA.synchronize()
            t0 = time()

            for (xb, yb) in train_loader
                grads = Flux.gradient(m -> loss_fn(m, xb, yb), model)
                Flux.update!(opt_state, model, grads[1])
            end

            CUDA.synchronize()
            epoch_time = time() - t0

            tl, ta = evaluate_loader(model, train_loader)
            vl, va = evaluate_loader(model, val_loader)
            mem_mib = CUDA.used_memory() / 2^20

            push!(results, (lr, bs, epoch, tl, vl, va, epoch_time, mem_mib))

            @printf("  epoch %2d | train_loss=%.4f | train_acc=%.2f%% | val_loss=%.4f | val_acc=%.2f%% | %6.1fs | %5.0f MiB\n",
                    epoch, tl, ta*100, vl, va*100, epoch_time, mem_mib)
        end

        model = nothing; opt_state = nothing
        train_loader = nothing; val_loader = nothing
        GC.gc(); CUDA.reclaim(); CUDA.synchronize()

        @printf("  → VRAM reclaimed. Free: %.0f MiB\n", CUDA.available_memory() / 2^20)
    end
end

# ==================================================================
# 6. SAVE RESULTS CSV + populate JSON results
# ==================================================================
results_csv = p("tuning_gpu_results.csv")
CSV.write(results_csv, results)
println("\nSaved ", results_csv, " (", nrow(results), " rows)")

run_metadata["results"] = [
    Dict{String, Any}(
        "lr"           => row.lr,
        "batch"        => row.batch,
        "epoch"        => row.epoch,
        "train_loss"   => row.train_loss,
        "val_loss"     => row.val_loss,
        "val_acc"      => row.val_acc,
        "epoch_time_s" => row.epoch_time_s,
        "gpu_mem_mib"  => row.gpu_mem_mib,
    )
    for row in eachrow(results)
]

# ==================================================================
# 7. PER-CONFIG SUMMARY
# ==================================================================
summary_df = DataFrame(
    lr                = Float64[],
    batch             = Int[],
    best_val_acc      = Float64[],
    best_epoch        = Int[],
    mean_epoch_time_s = Float64[]
)

for lr in learning_rates
    for bs in batch_sizes
        sub = filter(r -> r.lr == lr && r.batch == bs, results)
        if nrow(sub) > 0
            i = argmax(sub.val_acc)
            push!(summary_df, (
                lr, bs, sub.val_acc[i] * 100, sub.epoch[i], mean(sub.epoch_time_s)
            ))
        end
    end
end

summary_csv = p("tuning_gpu_summary.csv")
CSV.write(summary_csv, summary_df)

run_metadata["summary"] = [
    Dict{String, Any}(
        "lr"                => row.lr,
        "batch"             => row.batch,
        "best_val_acc"      => row.best_val_acc,
        "best_epoch"        => row.best_epoch,
        "mean_epoch_time_s" => row.mean_epoch_time_s,
    )
    for row in eachrow(summary_df)
]

println("\n" * "=" ^ 62)
println("SUMMARY BY CONFIGURATION")
println("=" ^ 62)
for r in eachrow(summary_df)
    @printf("LR=%.4f  Batch=%2d  →  best_val_acc=%.2f%% (epoch %d, %.1fs/epoch)\n",
            r.lr, r.batch, r.best_val_acc, r.best_epoch, r.mean_epoch_time_s)
end

best = results[argmax(results.val_acc), :]
println("\n" * "=" ^ 62)
println("BEST OVERALL CONFIGURATION")
println("=" ^ 62)
@printf("Learning rate : %.4f\n", best.lr)
@printf("Batch size    : %d\n",   best.batch)
@printf("Best val acc  : %.2f%%\n", best.val_acc * 100)
@printf("Best epoch    : %d\n",    best.epoch)
@printf("Epoch time    : %.1fs\n", best.epoch_time_s)
@printf("GPU memory    : %.0f MiB\n", best.gpu_mem_mib)
println("=" ^ 62)

# ==================================================================
# 8. PLOTS
# ==================================================================
try
    using Plots
    gr()

    p1 = plot(title = "GPU Tuning: Validation Loss",
              xlabel = "Epoch", ylabel = "Validation Loss",
              legend = :topright, size = (900, 550))
    for lr in learning_rates, bs in batch_sizes
        sub = filter(r -> r.lr == lr && r.batch == bs, results)
        nrow(sub) > 0 && plot!(p1, sub.epoch, sub.val_loss,
                                label = "LR=$(lr), B=$(bs)",
                                lw = 2, marker = :circle, markersize = 3)
    end
    savefig(p1, p("tuning_gpu_val_loss.png"))

    p2 = plot(title = "GPU Tuning: Validation Accuracy",
              xlabel = "Epoch", ylabel = "Validation Accuracy (%)",
              legend = :bottomright, size = (900, 550))
    for lr in learning_rates, bs in batch_sizes
        sub = filter(r -> r.lr == lr && r.batch == bs, results)
        nrow(sub) > 0 && plot!(p2, sub.epoch, sub.val_acc .* 100,
                                label = "LR=$(lr), B=$(bs)",
                                lw = 2, marker = :square, markersize = 3)
    end
    savefig(p2, p("tuning_gpu_val_acc.png"))

    p3 = bar(string.(summary_df.lr) .* " / " .* string.(summary_df.batch),
             summary_df.mean_epoch_time_s,
             title = "Average Epoch Time by Configuration",
             xlabel = "LR / Batch", ylabel = "Seconds per Epoch",
             legend = false, size = (900, 500))
    savefig(p3, p("tuning_gpu_epoch_time.png"))

    println("\nSaved plots: tuning_gpu_val_loss.png, tuning_gpu_val_acc.png, tuning_gpu_epoch_time.png")
catch e
    println("\n(Plotting skipped: $e)")
end

# ==================================================================
# 9. SAVE EVIDENCE JSON
# ==================================================================
run_metadata["best_config"] = Dict{String, Any}(
    "learning_rate"  => best.lr,
    "batch_size"     => best.batch,
    "best_val_acc"   => best.val_acc * 100,
    "best_epoch"     => best.epoch,
    "epoch_time_s"   => best.epoch_time_s,
    "gpu_memory_mib" => best.gpu_mem_mib,
)
run_metadata["run_ended_at"] = string(Dates.now())
run_metadata["environment"] = Dict{String, Any}(
    "JULIA_CUDA_USE_LOCAL_TOOLKIT" => get(ENV, "JULIA_CUDA_USE_LOCAL_TOOLKIT", "unset"),
    "JULIA_CUDA_USE_COMPAT"        => get(ENV, "JULIA_CUDA_USE_COMPAT", "unset"),
    "JULIA_CUDA_HARD_MEMORY_LIMIT" => get(ENV, "JULIA_CUDA_HARD_MEMORY_LIMIT", "unset"),
)

json_path = p("tuning_gpu_evidence.json")
open(json_path, "w") do io
    JSON.print(io, run_metadata, 2)
end

println("\n" * "=" ^ 62)
println("ALL EVIDENCE SAVED")
println("=" ^ 62)
println("Folder: ", OUT_DIR)
println("Contents:")
for f in sort(readdir(OUT_DIR))
    fpath = joinpath(OUT_DIR, f)
    size_kb = round(filesize(fpath) / 1024, digits=1)
    println("  ", rpad(f, 40), size_kb, " KB")
end
println("=" ^ 62)
println("Tuning complete.")