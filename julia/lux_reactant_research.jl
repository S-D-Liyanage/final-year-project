# lux_reactant_research.jl
# Research: Can Lux.jl + Reactant.jl beat Flux.jl / TensorFlow on MX230?
# Tries GPU, falls back to CPU if Reactant can't use the MX230.
# Produces timing + accuracy evidence for the thesis.

using Pkg
# Add packages if not installed
for pkg in ["Lux", "Reactant", "Enzyme", "MLDatasets", "MLUtils",
            "Optimisers", "OneHotArrays", "Random", "Statistics",
            "Printf", "CSV", "DataFrames", "Dates", "BSON", "Flux"]
    try
        @eval using $(Symbol(pkg))
    catch
        println("Installing $pkg ...")
        Pkg.add(pkg)
        @eval using $(Symbol(pkg))
    end
end

using Lux, Reactant, Enzyme, MLDatasets, MLUtils, Optimisers
using OneHotArrays, Random, Statistics, Printf, CSV, DataFrames
using Dates, BSON, Flux
using CUDA

# ==================================================================
# SECTION 0 — GPU DETECTION + REACTANT BACKEND SELECTION
# ==================================================================
println("=" ^ 70)
println("LUX + REACTANT RESEARCH SCRIPT")
println("=" ^ 70)

GPU_AVAILABLE = CUDA.functional()
if GPU_AVAILABLE
    println("GPU detected : ", CUDA.name(CUDA.device()))
    println("Compute cap  : ", CUDA.capability(CUDA.device()))
    println("CUDA runtime : ", CUDA.runtime_version())
else
    println("No GPU detected — running on CPU")
end

# Try to set Reactant to GPU; fall back to CPU if it fails
REACTANT_DEVICE = nothing
REACTANT_BACKEND = "cpu"
try
    if GPU_AVAILABLE
        Reactant.set_default_backend("gpu")
        # Force device creation — this will error if XLA can't use the GPU
        REACTANT_DEVICE = Reactant.reactant_device(; force=true)
        REACTANT_BACKEND = "gpu"
        println("Reactant backend : GPU ✅")
    else
        Reactant.set_default_backend("cpu")
        REACTANT_DEVICE = Reactant.reactant_device(; force=true)
        REACTANT_BACKEND = "cpu"
        println("Reactant backend : CPU")
    end
catch e
    println("Reactant GPU init failed: ", typeof(e))
    println("Falling back to CPU ...")
    Reactant.set_default_backend("cpu")
    REACTANT_DEVICE = Reactant.reactant_device(; force=true)
    REACTANT_BACKEND = "cpu"
end

println("=" ^ 70)

# ==================================================================
# SECTION 1 — OUTPUT FOLDER
# ==================================================================
RUN_TS = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
OUT_DIR = "lux_reactant_research_$(RUN_TS)"
mkpath(OUT_DIR)
p(f) = joinpath(OUT_DIR, f)
println("Output folder: ", OUT_DIR)

# ==================================================================
# SECTION 2 — LOAD FER-2013 DATA
# ==================================================================
println("\nLoading FER-2013 data ...")
BSON.@load "fer_data.bson" X y train_idx val_idx test_idx

# Use a subset for CPU feasibility
TRAIN_N = 5000
VAL_N   = 1000

rng = MersenneTwister(42)
tp = randperm(rng, length(train_idx))[1:min(TRAIN_N, length(train_idx))]
vp = randperm(rng, length(val_idx))[1:min(VAL_N, length(val_idx))]

X_train = Float32.(X[:, :, :, train_idx[tp]])
y_train = Float32.(y[:, train_idx[tp]])
X_val   = Float32.(X[:, :, :, val_idx[vp]])
y_val   = Float32.(y[:, val_idx[vp]])
X_test  = Float32.(X[:, :, :, test_idx])
y_test  = Float32.(y[:, test_idx])

println("Train: ", size(X_train, 4), " | Val: ", size(X_val, 4), " | Test: ", size(X_test, 4))

# ==================================================================
# SECTION 3 — MODEL DEFINITION (Lux.jl)
# ==================================================================
println("\nDefining Lux CNN model ...")

function build_lux_model()
    return Lux.Chain(
        Lux.Conv((3,3), 1 => 32, Lux.relu; pad=SamePad()),
        Lux.MaxPool((2,2)),
        Lux.Conv((3,3), 32 => 64, Lux.relu; pad=SamePad()),
        Lux.MaxPool((2,2)),
        Lux.Conv((3,3), 64 => 128, Lux.relu; pad=SamePad()),
        Lux.BatchNorm(128),
        Lux.MaxPool((2,2)),
        Lux.FlattenLayer(),
        Lux.Dense(4608 => 256, Lux.relu),
        Lux.Dropout(0.5),
        Lux.Dense(256 => 7)
    )
end

model = build_lux_model()
ps, st = Lux.setup(rng, model)
n_params = sum(length, ps)
println("Parameters: ", n_params)

# ==================================================================
# SECTION 4 — LOSS + TRAINING STEP (Reactant-compatible)
# ==================================================================
function loss_fn(model, ps, st, x, y)
    logits, st_new = model(x, ps, st)
    return Flux.logitcrossentropy(logits, y), st_new
end

# Reactant-compiled training step
function train_step(model, ps, st, opt_state, x, y)
    (loss, st_new), grads = Enzyme.gradient(
        Enzyme.Reverse,
        (m, p, s, x, y) -> loss_fn(m, p, s, x, y)[1],
        Const(model), ps, st, Const(x), Const(y)
    )
    opt_state_new, ps_new = Optimisers.update(opt_state, ps, grads)
    return loss, ps_new, st_new, opt_state_new
end

# ==================================================================
# SECTION 5 — DATA LOADERS
# ==================================================================
BATCH_SIZE = 32
train_loader = DataLoader((X_train, y_train); batchsize=BATCH_SIZE, shuffle=true)
val_loader   = DataLoader((X_val,   y_val);   batchsize=BATCH_SIZE)
test_loader  = DataLoader((X_test,  y_test);  batchsize=BATCH_SIZE)

# ==================================================================
# SECTION 6 — MOVE TO REACTANT DEVICE
# ==================================================================
println("\nMoving model to Reactant device (", REACTANT_BACKEND, ") ...")

try
    # Convert model parameters and state to Reactant device
    ps_dev = ps |> Reactant.to_rarray
    st_dev = st |> Reactant.to_rarray
    println("Model moved to Reactant device ✅")
catch e
    println("Failed to move model to Reactant device: ", typeof(e))
    println("Falling back to CPU Reactant backend ...")
    Reactant.set_default_backend("cpu")
    REACTANT_DEVICE = Reactant.reactant_device(; force=true)
    REACTANT_BACKEND = "cpu"
    ps_dev = ps |> Reactant.to_rarray
    st_dev = st |> Reactant.to_rarray
end

# ==================================================================
# SECTION 7 — TRAINING LOOP
# ==================================================================
EPOCHS = 10
LEARNING_RATE = 0.001

opt_state = Optimisers.setup(Optimisers.Adam(LEARNING_RATE), ps_dev)

history = DataFrame(
    epoch = Int[],
    train_loss = Float64[],
    train_acc = Float64[],
    val_loss = Float64[],
    val_acc = Float64[],
    epoch_time_s = Float64[]
)

println("\n" * "=" ^ 70)
println("TRAINING — Lux + Reactant | Backend: $REACTANT_BACKEND")
println("LR=$LEARNING_RATE | Batch=$BATCH_SIZE | Epochs=$EPOCHS")
println("=" ^ 70)

total_start = time()

for epoch in 1:EPOCHS
    t0 = time()

    # ---- Training ----
    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for (xb, yb) in train_loader
        # Move batch to Reactant device
        xb_dev = xb |> Reactant.to_rarray
        yb_dev = yb |> Reactant.to_rarray

        # Compiled training step
        loss, ps_dev, st_dev, opt_state = Reactant.@jit train_step(
            model, ps_dev, st_dev, opt_state, xb_dev, yb_dev
        )

        train_loss_sum += Float64(loss) * size(xb, 4)
        logits, _ = model(xb_dev, ps_dev, st_dev)
        train_correct += count(Flux.onecold(Array(logits)) .== Flux.onecold(yb))
        train_count += size(xb, 4)
    end

    epoch_time = time() - t0

    # ---- Validation ----
    val_loss_sum = 0.0
    val_correct = 0
    val_count = 0

    for (xb, yb) in val_loader
        xb_dev = xb |> Reactant.to_rarray
        yb_dev = yb |> Reactant.to_rarray
        logits, _ = model(xb_dev, ps_dev, st_dev)
        loss = Flux.logitcrossentropy(logits, yb_dev)
        val_loss_sum += Float64(loss) * size(xb, 4)
        val_correct += count(Flux.onecold(Array(logits)) .== Flux.onecold(yb))
        val_count += size(xb, 4)
    end

    tl = train_loss_sum / train_count
    ta = train_correct / train_count
    vl = val_loss_sum / val_count
    va = val_correct / val_count

    push!(history, (epoch, tl, ta, vl, va, epoch_time))

    @printf("Epoch %2d | train_loss=%.4f | train_acc=%.2f%% | val_loss=%.4f | val_acc=%.2f%% | %.1fs\n",
            epoch, tl, ta*100, vl, va*100, epoch_time)
end

total_train_time = time() - total_start

# ==================================================================
# SECTION 8 — TEST EVALUATION
# ==================================================================
println("\n" * "=" ^ 70)
println("TEST EVALUATION")
println("=" ^ 70)

test_loss_sum = 0.0
test_correct = 0
test_count = 0

for (xb, yb) in test_loader
    xb_dev = xb |> Reactant.to_rarray
    yb_dev = yb |> Reactant.to_rarray
    logits, _ = model(xb_dev, ps_dev, st_dev)
    loss = Flux.logitcrossentropy(logits, yb_dev)
    test_loss_sum += Float64(loss) * size(xb, 4)
    test_correct += count(Flux.onecold(Array(logits)) .== Flux.onecold(yb))
    test_count += size(xb, 4)
end

test_loss = test_loss_sum / test_count
test_acc = test_correct / test_count

println("Test loss     : ", round(test_loss, digits=4))
println("Test accuracy : ", round(test_acc*100, digits=2), "%")

# ==================================================================
# SECTION 9 — SAVE RESULTS
# ==================================================================
CSV.write(p("lux_reactant_epoch_history.csv"), history)
CSV.write(p("lux_reactant_summary.csv"), DataFrame(
    metric = ["framework", "backend", "gpu_name", "compute_cap",
              "learning_rate", "batch_size", "epochs",
              "train_images", "val_images", "test_images",
              "best_epoch", "best_val_accuracy",
              "test_accuracy", "test_loss",
              "total_train_time_min", "avg_epoch_time_s",
              "total_parameters"],
    value = Any[
        "Lux.jl + Reactant.jl", REACTANT_BACKEND,
        GPU_AVAILABLE ? string(CUDA.name(CUDA.device())) : "CPU",
        GPU_AVAILABLE ? string(CUDA.capability(CUDA.device())) : "N/A",
        LEARNING_RATE, BATCH_SIZE, EPOCHS,
        size(X_train, 4), size(X_val, 4), size(X_test, 4),
        argmin(history.val_loss), round(maximum(history.val_acc)*100, digits=2),
        round(test_acc*100, digits=2), round(test_loss, digits=4),
        round(total_train_time/60, digits=2),
        round(mean(history.epoch_time_s), digits=2),
        n_params
    ]
))

# ==================================================================
# SECTION 10 — FINAL REPORT
# ==================================================================
println("\n" * "=" ^ 70)
println("LUX + REACTANT RESEARCH RESULTS")
println("=" ^ 70)
@printf("Backend           : %s\n", REACTANT_BACKEND)
@printf("Test accuracy     : %.2f%%\n", test_acc*100)
@printf("Best val accuracy : %.2f%%\n", maximum(history.val_acc)*100)
@printf("Avg epoch time    : %.2f s\n", mean(history.epoch_time_s))
@printf("Total training    : %.2f min\n", total_train_time/60)
@printf("Total parameters  : %d\n", n_params)
println("=" ^ 70)
println("\nEvidence folder: ", OUT_DIR)
for f in sort(readdir(OUT_DIR))
    println("  ", rpad(f, 50), round(filesize(p(f))/1024, digits=1), " KB")
end