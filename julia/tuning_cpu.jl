# tuning_cpu.jl
# Hyperparameter tuning on CPU (Intel i5 10th gen)
# Loads fer_data.bson if present, otherwise parses fer2013.csv directly.
# Architecture: exactly as in the thesis (FER-2013, 48x48x1)

using CSV, DataFrames, Flux, BSON, Random, Statistics, Printf
using MLUtils: DataLoader

# ==================================================================
# 1. DATA LOADING — BSON if available, CSV otherwise
# ==================================================================
function load_data(csv_path::String, bson_path::String)
    if isfile(bson_path)
        println("Loading $bson_path (fast path)...")
        BSON.@load bson_path X y train_idx val_idx test_idx
        return (
            X_train = X[:, :, :, train_idx], y_train = y[:, train_idx],
            X_val   = X[:, :, :, val_idx],   y_val   = y[:, val_idx],
            X_test  = X[:, :, :, test_idx],  y_test  = y[:, test_idx]
        )
    end

    println("BSON not found — parsing $csv_path (slow path)...")
    df = CSV.File(csv_path) |> DataFrame

    pixels_col  = df.pixels
    emotion_col = df.emotion
    usage_col   = df.Usage

    n = length(pixels_col)
    println("Total rows in file: $n")

    X = zeros(Float32, 48, 48, 1, n)
    y = zeros(Int32, n)

    buf = Vector{Float32}(undef, 2304)
    println("Parsing and normalizing pixels...")
    @inbounds for i in 1:n
        parts = split(pixels_col[i], ' ')
        for j in 1:2304
            buf[j] = parse(Float32, parts[j])
        end
        X[:, :, 1, i] = reshape(buf, 48, 48) ./ 255.0f0
        y[i] = emotion_col[i]
    end

    y_onehot = Flux.onehotbatch(y, 0:6)

    println("Splitting by Usage column...")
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
# 3. LOAD + SUBSET
# ==================================================================
data = load_data("fer2013.csv", "fer_data.bson")

TRAIN_N = 8000
VAL_N   = 1500

Random.seed!(42)
train_perm = randperm(size(data.X_train, 4))[1:TRAIN_N]
val_perm   = randperm(size(data.X_val,   4))[1:VAL_N]

X_train = data.X_train[:, :, :, train_perm]
y_train = data.y_train[:, train_perm]
X_val   = data.X_val[:, :, :, val_perm]
y_val   = data.y_val[:, val_perm]

println("\nTuning on CPU")
println("  Train subset: $(size(X_train, 4)) images")
println("  Val subset:   $(size(X_val, 4)) images")

# ==================================================================
# 4. GRID SEARCH
# ==================================================================
learning_rates = [0.0005, 0.001, 0.005]
batch_sizes    = [32, 64]
TUNE_EPOCHS    = 8

results = DataFrame(
    lr = Float64[], batch = Int[], epoch = Int[],
    train_loss = Float64[], val_loss = Float64[],
    val_acc = Float64[], epoch_time_s = Float64[]
)

for lr in learning_rates
    for bs in batch_sizes
        println("\n=== LR=$lr | Batch=$bs ===")

        model     = build_model()
        opt_state = Flux.setup(Adam(lr), model)

        train_loader = DataLoader((X_train, y_train); batchsize=bs, shuffle=true)
        val_loader   = DataLoader((X_val,   y_val);   batchsize=bs)

        for epoch in 1:TUNE_EPOCHS
            t0 = time()

            for (xb, yb) in train_loader
                grads = Flux.gradient(m -> loss_fn(m, xb, yb), model)
                Flux.update!(opt_state, model, grads[1])
            end

            epoch_time = time() - t0

            train_loss = mean([loss_fn(model, xb, yb) for (xb, yb) in train_loader])
            val_loss   = mean([loss_fn(model, xb, yb) for (xb, yb) in val_loader])
            val_acc    = mean([mean(Flux.onecold(model(xb)) .== Flux.onecold(yb))
                              for (xb, yb) in val_loader])

            push!(results, (lr, bs, epoch, train_loss, val_loss, val_acc, epoch_time))

            @printf("  epoch %d | train=%.4f | val=%.4f | acc=%.2f%% | %.1fs\n",
                    epoch, train_loss, val_loss, val_acc*100, epoch_time)
        end
    end
end

CSV.write("tuning_cpu_results.csv", results)
println("\nSaved tuning_cpu_results.csv")

best = results[argmax(results.val_acc), :]
println("\n=== BEST CPU CONFIGURATION ===")
println("Learning rate : ", best.lr)
println("Batch size    : ", best.batch)
println("Best val acc  : ", round(best.val_acc * 100, digits=2), "%")
println("Epoch time    : ", round(best.epoch_time_s, digits=2), " s")