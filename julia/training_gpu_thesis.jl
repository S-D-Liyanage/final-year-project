# training_gpu_thesis.jl — v3.1
# Fixes: (1) removed rotation (imrotate causes OffsetArray mismatch),
#        (2) keeps flip + shift augmentation, (3) cosine LR for smooth curves.

ENV["JULIA_CUDA_HARD_MEMORY_LIMIT"] = "1700MiB"

using CUDA
using cuDNN
if !CUDA.functional(); error("CUDA not functional"); end

using CSV, DataFrames, Flux, BSON, Random, Statistics, Printf
using JSON, Dates, LinearAlgebra
using MLUtils: DataLoader

GPU_NAME = CUDA.name(CUDA.device())
println("=" ^ 66)
println("JULIA — THESIS REPRODUCTION v3.1 (flip + shift aug, cosine LR)")
println("=" ^ 66)
println("GPU: ", GPU_NAME)
println("=" ^ 66)

RUN_STARTED_AT = Dates.now()
RUN_TIMESTAMP  = Dates.format(RUN_STARTED_AT, "yyyymmdd_HHMMSS")
OUT_DIR        = "julia_thesis_v3_$(RUN_TIMESTAMP)"
mkpath(OUT_DIR)
p(fname) = joinpath(OUT_DIR, fname)
WALL_START = time()

INITIAL_LR = 0.001
FINAL_LR   = 1e-5
BATCH_SIZE = 64
EPOCHS     = 50
TRAIN_N    = 28709
VAL_N      = 3589

# ==================================================================
# DATA
# ==================================================================
function load_data(bson_path::String)
    if !isfile(bson_path); error("$bson_path not found"); end
    BSON.@load bson_path X y train_idx val_idx test_idx
    return (
        X_train = X[:, :, :, train_idx], y_train = y[:, train_idx],
        X_val   = X[:, :, :, val_idx],   y_val   = y[:, val_idx],
        X_test  = X[:, :, :, test_idx],  y_test  = y[:, test_idx]
    )
end

# ==================================================================
# MODEL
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

# GPU-safe augmentation: flip (p=0.5) + shift ±2px (p=0.4). No rotation.
function augment_batch_gpu(xb_gpu)
    xb = Array(xb_gpu)      # bring to CPU
    n = size(xb, 4)
    for i in 1:n
        img = @view xb[:, :, 1, i]
        if rand() < 0.5
            img .= reverse(img, dims=2)
        end
        if rand() < 0.4
            dx = rand(-2:2)
            dy = rand(-2:2)
            img .= circshift(img, (dy, dx))
        end
    end
    return gpu(xb)
end

function evaluate(model, loader)
    tl = 0.0; tc = 0; tn = 0
    for (xb, yb) in loader
        logits = model(xb)
        tl += Float64(loss_fn(model, xb, yb)) * size(xb, 4)
        tc += count(Flux.onecold(logits) .== Flux.onecold(yb))
        tn += size(xb, 4)
    end
    return tl / tn, tc / tn
end

cosine_lr(epoch, total, lr_max; lr_min=1e-6) =
    lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(π * (epoch - 1) / total))

# ==================================================================
# LOAD
# ==================================================================
data = load_data("fer_data.bson")
println("\nDataset: Train=", size(data.X_train, 4),
        " Val=", size(data.X_val, 4),
        " Test=", size(data.X_test, 4))

Random.seed!(42)
train_perm = randperm(size(data.X_train, 4))[1:min(TRAIN_N, size(data.X_train, 4))]
val_perm   = randperm(size(data.X_val,   4))[1:min(VAL_N,   size(data.X_val, 4))]

X_train = gpu(data.X_train[:, :, :, train_perm]); y_train = gpu(Float32.(data.y_train[:, train_perm]))
X_val   = gpu(data.X_val[:, :, :, val_perm]);     y_val   = gpu(Float32.(data.y_val[:, val_perm]))
X_test  = gpu(data.X_test);                       y_test  = gpu(Float32.(data.y_test))
CUDA.synchronize()
data = nothing; GC.gc(); CUDA.synchronize()

# ==================================================================
# TRAINING
# ==================================================================
println("\n" * "=" ^ 66)
println("TRAINING — LR=cosine($INITIAL_LR → $FINAL_LR) | Batch=$BATCH_SIZE | Epochs=$EPOCHS")
println("Augmentation: flip (p=0.5) + shift ±2px (p=0.4)")
println("=" ^ 66)

function train_model(model, train_loader, val_loader; epochs, lr_max, lr_min)
    history = DataFrame(epoch=Int[], lr=Float64[], train_loss=Float64[], train_acc=Float64[],
                        val_loss=Float64[], val_acc=Float64[],
                        epoch_time_s=Float64[], gpu_mem_mib=Float64[])

    best_val_loss = Inf; best_val_acc = 0.0; best_epoch = 0
    best_state = nothing

    for epoch in 1:epochs
        current_lr = cosine_lr(epoch, epochs, lr_max; lr_min=lr_min)
        opt_state = Flux.setup(Adam(current_lr), model)

        CUDA.synchronize(); t0 = time()
        tl_sum = 0.0; tc = 0; tn = 0
        for (xb, yb) in train_loader
            xb = augment_batch_gpu(xb)
            (loss, logits), grads = Flux.withgradient(model) do m
                l = m(xb); (loss_fn(m, xb, yb), l)
            end
            Flux.update!(opt_state, model, grads[1])
            tl_sum += Float64(loss) * size(xb, 4)
            tc += count(Flux.onecold(logits) .== Flux.onecold(yb))
            tn += size(xb, 4)
        end
        CUDA.synchronize(); et = time() - t0

        tl = tl_sum / tn; ta = tc / tn
        vl, va = evaluate(model, val_loader)
        mem = CUDA.used_memory() / 2^20

        push!(history, (epoch, current_lr, tl, ta, vl, va, et, mem))

        if vl < best_val_loss
            best_val_loss = vl; best_val_acc = va; best_epoch = epoch
            best_state = deepcopy(Flux.state(model))
            marker = "★"
        else
            marker = " "
        end

        @printf("%s Epoch %2d | lr=%.6f | train_loss=%.4f | train_acc=%.2f%% | val_loss=%.4f | val_acc=%.2f%% | %5.1fs | %4.0f MiB\n",
                marker, epoch, current_lr, tl, ta*100, vl, va*100, et, mem)
    end
    return history, best_val_acc, best_val_loss, best_epoch, best_state
end

model = build_model() |> gpu
n_params = sum(length, Flux.trainables(model))
println("Model parameters: ", n_params)
println("=" ^ 66)

train_loader = DataLoader((X_train, y_train); batchsize=BATCH_SIZE, shuffle=true)
val_loader   = DataLoader((X_val,   y_val);   batchsize=BATCH_SIZE)
test_loader  = DataLoader((X_test,  y_test);  batchsize=BATCH_SIZE)

train_start = time()
history, best_val_acc, best_val_loss, best_epoch, best_state =
    train_model(model, train_loader, val_loader;
                epochs=EPOCHS, lr_max=INITIAL_LR, lr_min=FINAL_LR)
total_train_time = time() - train_start

Flux.loadmodel!(model, best_state)
println("\nBest epoch: $best_epoch | Best val acc: $(round(best_val_acc*100, digits=2))%")

# ==================================================================
# TEST
# ==================================================================
CUDA.synchronize()
test_loss, test_acc = evaluate(model, test_loader)

CUDA.synchronize(); t0 = time()
for (xb, _) in test_loader; model(xb); end
CUDA.synchronize()
inf_per_image_ms = ((time() - t0) / size(X_test, 4)) * 1000

@printf("Test loss        : %.4f\n", test_loss)
@printf("Test accuracy    : %.2f%%\n", test_acc * 100)
@printf("Inference        : %.2f ms/image\n", inf_per_image_ms)

# ==================================================================
# CONFUSION
# ==================================================================
function collect_preds(model, loader)
    yt = Int[]; yp = Int[]; yc = Float64[]
    for (xb, yb) in loader
        logits = model(xb); probs = Flux.softmax(logits)
        append!(yt, Flux.onecold(yb)); append!(yp, Flux.onecold(logits))
        append!(yc, vec(maximum(Array(probs), dims=1)))
    end
    return yt, yp, yc
end

y_true, y_pred, y_conf = collect_preds(model, test_loader)
cm = zeros(Int, 7, 7)
for (t, pv) in zip(y_true, y_pred); cm[t, pv] += 1; end

precision = zeros(Float64, 7); recall = zeros(Float64, 7); f1 = zeros(Float64, 7)
for i in 1:7
    tp = cm[i,i]; fp = sum(cm[:,i]) - tp; fn = sum(cm[i,:]) - tp
    precision[i] = tp / (tp + fp + 1e-9)
    recall[i]    = tp / (tp + fn + 1e-9)
    f1[i]        = 2 * precision[i] * recall[i] / (precision[i] + recall[i] + 1e-9)
end

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
CSV.write(p("julia_thesis_per_class_metrics.csv"),
    DataFrame(emotion=EMOTIONS,
              precision=round.(precision .* 100, digits=2),
              recall=round.(recall .* 100, digits=2),
              f1_score=round.(f1 .* 100, digits=2)))
CSV.write(p("julia_thesis_predictions.csv"),
    DataFrame(index=1:length(y_true),
              true_label=[EMOTIONS[i] for i in y_true],
              pred_label=[EMOTIONS[i] for i in y_pred],
              confidence=round.(y_conf, digits=4)))

CSV.write(p("julia_thesis_summary.csv"), DataFrame(
    metric = ["language","device","gpu_name","cuda_runtime",
              "learning_rate","lr_schedule","batch_size","epochs_set","actual_epochs",
              "train_images","val_images","test_images",
              "best_epoch","best_val_accuracy","best_val_loss",
              "test_accuracy","test_loss",
              "total_train_time_min","avg_epoch_time_s",
              "inference_ms_per_image","total_parameters","peak_gpu_memory_mib"],
    value = Any["Julia (Flux.jl)","GPU",GPU_NAME,string(CUDA.runtime_version()),
                INITIAL_LR,"cosine (1e-3 → 1e-5)",BATCH_SIZE,EPOCHS,history.epoch[end],
                size(X_train,4),size(X_val,4),size(X_test,4),
                best_epoch,round(best_val_acc*100,digits=2),round(best_val_loss,digits=4),
                round(test_acc*100,digits=2),round(test_loss,digits=4),
                round(total_train_time/60,digits=2),
                round(mean(history.epoch_time_s),digits=2),
                round(inf_per_image_ms,digits=2),n_params,
                round(maximum(history.gpu_mem_mib),digits=1)]))
CSV.write(p("julia_thesis_epoch_history.csv"), history)

# ==================================================================
# PLOTS
# ==================================================================
using Plots; gr()
er = history.epoch

p1 = plot(er, history.train_loss, label="Train", xlabel="Epoch", ylabel="Loss",
          title="Julia v3 — Loss", lw=2, marker=:circle, markersize=4, color=:blue)
plot!(p1, er, history.val_loss, label="Val", lw=2, marker=:square, markersize=4, color=:red)
vline!(p1, [best_epoch], label="Best ($best_epoch)", linestyle=:dash, color=:green)
savefig(p1, p("julia_thesis_loss_curve.png"))

p2 = plot(er, history.train_acc .* 100, label="Train", xlabel="Epoch", ylabel="Accuracy (%)",
          title="Julia v3 — Accuracy", lw=2, marker=:circle, markersize=4, color=:green, ylim=(0,100))
plot!(p2, er, history.val_acc .* 100, label="Val", lw=2, marker=:square, markersize=4, color=:orange)
hline!(p2, [test_acc*100], label="Test ($(round(test_acc*100, digits=2))%)",
       linestyle=:dash, color=:purple, lw=2)
vline!(p2, [best_epoch], label="Best ($best_epoch)", linestyle=:dash, color=:gray)
savefig(p2, p("julia_thesis_accuracy_curve.png"))

p3 = heatmap(EMOTIONS, EMOTIONS, cm, title="Julia v3 — Confusion Matrix",
             xlabel="Predicted", ylabel="True", color=:blues, aspect_ratio=:equal)
savefig(p3, p("julia_thesis_confusion_matrix.png"))

cm_norm = cm ./ sum(cm, dims=2)
p4 = heatmap(EMOTIONS, EMOTIONS, cm_norm, title="Julia v3 — Normalized CM",
             xlabel="Predicted", ylabel="True", color=:viridis, aspect_ratio=:equal)
savefig(p4, p("julia_thesis_confusion_matrix_normalized.png"))

p5 = groupedbar(EMOTIONS, [precision.*100 recall.*100 f1.*100],
                label=["Precision" "Recall" "F1"], xlabel="Emotion", ylabel="Score (%)",
                title="Julia v3 — Per-Class", ylim=(0,100), bar_width=0.8)
savefig(p5, p("julia_thesis_per_class.png"))

p_time = plot(er, history.epoch_time_s, label="Epoch time", xlabel="Epoch", ylabel="s",
              title="Julia v3 — Epoch Time", lw=2, color=:teal, marker=:square, markersize=4)
savefig(p_time, p("julia_thesis_epoch_time.png"))

p_lr = plot(er, history.lr, label="LR", xlabel="Epoch", ylabel="LR",
            title="Julia v3 — Cosine LR", lw=2, color=:purple, yscale=:log10)
savefig(p_lr, p("julia_thesis_lr_schedule.png"))

p6 = plot(
    plot(er, history.train_loss, label="Train", xlabel="", ylabel="Loss", title="Loss", lw=2),
    plot!(er, history.val_loss, label="Val", lw=2),
    plot(er, history.train_acc .* 100, label="Train", xlabel="", ylabel="Acc %", title="Accuracy", lw=2),
    plot!(er, history.val_acc .* 100, label="Val", lw=2),
    p_time, p3,
    layout=(3,2), size=(1300,1200),
    plot_title="Julia v3 — Test Acc $(round(test_acc*100, digits=2))%"
)
savefig(p6, p("julia_thesis_dashboard.png"))

# ==================================================================
# FINAL
# ==================================================================
WALL_TOTAL = time() - WALL_START
println("\n" * "=" ^ 66)
println("JULIA v3 — RESULTS")
println("=" ^ 66)
@printf("Test accuracy      : %.2f%%\n", test_acc*100)
@printf("Best val accuracy  : %.2f%% (epoch %d)\n", best_val_acc*100, best_epoch)
@printf("Epochs trained     : %d\n", history.epoch[end])
@printf("Total training     : %.2f min\n", total_train_time/60)
@printf("Avg epoch time     : %.2f s\n", mean(history.epoch_time_s))
@printf("Inference          : %.2f ms/image\n", inf_per_image_ms)
@printf("Total wall time    : %.2f min\n", WALL_TOTAL/60)
println("=" ^ 66)
println("\nEvidence folder: ", OUT_DIR)
for f in sort(readdir(OUT_DIR))
    println("  ", rpad(f, 50), round(filesize(joinpath(OUT_DIR, f))/1024, digits=1), " KB")
end