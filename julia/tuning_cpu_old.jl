# tuning_cpu.jl
# Hyperparameter grid search on CPU (Intel i5 10th gen)

using Flux, BSON, MLUtils, CSV, DataFrames, Random, Statistics, Printf

# ------------------------------------------------------------------
# 1. Load preprocessed data
# ------------------------------------------------------------------
BSON.@load "fer_data.bson" X y train_idx val_idx test_idx

# Smaller subset for CPU tuning
TUNE_TRAIN = 4_000
TUNE_VAL   = 1_000

Random.seed!(42)
train_subset = train_idx[1:min(TUNE_TRAIN, length(train_idx))]
val_subset   = val_idx[1:min(TUNE_VAL,   length(val_idx))]

X_train = X[:, :, :, train_subset]
y_train = y[:, train_subset]
X_val   = X[:, :, :, val_subset]
y_val   = y[:, val_subset]

println("Train subset: ", size(X_train, 4), " | Val subset: ", size(X_val, 4))
println("Running on CPU — this will be slower than the GPU script.")

# ------------------------------------------------------------------
# 2. Model — exactly as specified in the thesis
# ------------------------------------------------------------------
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

# ------------------------------------------------------------------
# 3. Grid search (reduced grid — CPU is slow)
# ------------------------------------------------------------------
learning_rates = [0.001, 0.005]     # drop 0.0005 to save time on CPU
batch_sizes    = [32, 64]
TUNE_EPOCHS    = 3                  # fewer epochs on CPU

results = DataFrame(
    lr = Float64[], batch = Int[], epoch = Int[],
    train_loss = Float64[], val_loss = Float64[],
    val_acc = Float64[], epoch_time_s = Float64[]
)

loss_fn(m, x, y) = Flux.logitcrossentropy(m(x), y)

for lr in learning_rates
    for bs in batch_sizes
        println("\n=== LR=$lr  |  Batch=$bs ===")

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

            @printf("  epoch %d | train_loss=%.4f | val_loss=%.4f | val_acc=%.2f%% | %.1fs\n",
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