"""
03_train_cpu.jl — Final model training on FER-2013 (Julia + Flux, CPU).

- Train: 10,000 seeded subset of Training split
- Val:   2,000  seeded subset of PublicTest split
- Test:  full 3,589 PrivateTest split (final evaluation only)
- LR cosine 5e-4 → 1e-5, BS=32
- Up to 50 epochs, patience 10
- Best weights (by val_accuracy) restored before test

Output:
  results/julia_cpu/{training.json, training_history.csv, environment.json}
"""

using Flux, BSON, JSON3, Printf, Random, Statistics, LinearAlgebra
using Base.Threads

BLAS.set_num_threads(4)

const ROOT = dirname(@__DIR__)
const DATA = joinpath(ROOT, "data")
const OUT  = joinpath(ROOT, "results", "julia_cpu")
mkpath(OUT)

# ---------- Hyperparameters ----------
const LR_INIT   = 5f-4
const LR_MIN    = 1f-5
const BS        = 32
const EPOCHS    = 50
const PATIENCE  = 10
const TRAIN_N   = 10000
const VAL_N     = 2000
const SEED      = 42
const N_CLASSES = 7

# ---------- Monitor ----------
mutable struct Monitor
    peak_rss_mb::Float64
    peak_cpu_pct::Float64
    stop::Bool
    task::Union{Task,Nothing}
end
Monitor() = Monitor(0.0, 0.0, false, nothing)

function _proc_cpu_seconds()
    try
        s = read("/proc/self/stat", String)
        parts = split(s, ' ')
        return (parse(Float64, parts[14]) + parse(Float64, parts[15])) / 100.0
    catch
        return 0.0
    end
end

function _monitor_loop(m::Monitor)
    last_cpu = _proc_cpu_seconds(); last_t = time()
    while !m.stop
        try
            m.peak_rss_mb = max(m.peak_rss_mb, Sys.maxrss() / 1024 / 1024)
            cpu_now = _proc_cpu_seconds(); t_now = time()
            dt = t_now - last_t
            if cpu_now > 0 && dt > 0
                m.peak_cpu_pct = max(m.peak_cpu_pct, (cpu_now - last_cpu) / dt * 100.0)
            end
            last_cpu = cpu_now; last_t = t_now
        catch
        end
        sleep(0.5)
    end
end
start_monitor!(m::Monitor) = (m.task = Threads.@spawn _monitor_loop(m))
function stop_monitor!(m::Monitor)
    m.stop = true
    if m.task !== nothing
        try; wait(m.task); catch; end
    end
end

# ---------- Model (same architecture as GPU) ----------
function build_model()
    Chain(
        Conv((3,3), 1=>32,  relu; pad=SamePad()), MaxPool((2,2)),
        Conv((3,3), 32=>64, relu; pad=SamePad()), MaxPool((2,2)),
        Conv((3,3), 64=>128, relu; pad=SamePad()), BatchNorm(128), MaxPool((2,2)),
        Flux.flatten,
        Dense(4608 => 256, relu),
        Dropout(0.5f0),
        Dense(256 => N_CLASSES),
    )
end

# ---------- Augmentation (vertical flip, in-place, CPU) ----------
@inline function augment!(xb::Array{Float32,4}, mask::Array{Float32,4})
    n = size(xb, 4)
    mask_v = @view mask[:, :, :, 1:n]
    rand!(mask_v)
    @inbounds xb .= ifelse.(mask_v .< 0.5f0, reverse(xb, dims=1), xb)
    return xb
end

# ---------- Train one epoch ----------
function train_epoch!(model, opt, X, Y, perm, bs, mask, N)
    ep_loss = 0.0; ep_corr = 0; n = 0
    @inbounds for i in 1:bs:N
        j = min(i + bs - 1, N)
        idx = @view perm[i:j]
        xb = X[:, :, :, idx]
        yb = Y[:, idx]

        augment!(xb, mask)

        (l, logits), gs = Flux.withgradient(model) do m
            out = m(xb)
            (Flux.logitcrossentropy(out, yb), out)
        end
        Flux.update!(opt, model, gs[1])

        nb = size(xb, 4)
        ep_loss += Float64(l) * nb
        ep_corr += sum(argmax(logits, dims=1) .== argmax(yb, dims=1))
        n += nb
    end
    return ep_loss / n, ep_corr / n
end

# ---------- Evaluate (test mode ON) ----------
function evaluate(model, X, Y, bs)
    model = Flux.testmode!(model, true)
    vl = 0.0; va_c = 0; n = 0
    @inbounds for i in 1:bs:size(X, 4)
        j = min(i + bs - 1, size(X, 4))
        xb = X[:, :, :, i:j]; yb = Y[:, i:j]
        out = model(xb)
        vl   += Float64(Flux.logitcrossentropy(out, yb)) * size(xb, 4)
        va_c += sum(argmax(out, dims=1) .== argmax(yb, dims=1))
        n    += size(xb, 4)
    end
    model = Flux.testmode!(model, false)
    return vl / n, va_c / n
end

# ---------- Confusion matrix ----------
function per_class_confusion(model, X, Y, bs)
    model = Flux.testmode!(model, true)
    cm = zeros(Int, N_CLASSES, N_CLASSES)
    for i in 1:bs:size(X, 4)
        j = min(i + bs - 1, size(X, 4))
        out = model(X[:, :, :, i:j])
        pred_ci = Array(argmax(out, dims=1))
        true_ci = Array(argmax(Y[:, i:j], dims=1))
        for k in 1:length(pred_ci)
            cm[true_ci[k][1], pred_ci[k][1]] += 1
        end
    end
    model = Flux.testmode!(model, false)
    return cm
end

# ---------- Cosine LR ----------
cosine_lr(ep, max_ep) = LR_MIN + 0.5f0 * (LR_INIT - LR_MIN) *
                        (1f0 + cos(Float32(pi) * Float32(ep) / Float32(max_ep)))

# ==================================================================
# Main
# ==================================================================
function main()
    @printf("Device: CPU\n")
    @printf("Julia: %s  Flux: %s  BLAS threads: %d\n",
            VERSION, pkgversion(Flux), BLAS.get_num_threads())
    @printf("Config: LR=%g→%g (cosine)  BS=%d  EPOCHS≤%d  PATIENCE=%d\n",
            LR_INIT, LR_MIN, BS, EPOCHS, PATIENCE)
    @printf("Subset: %d train / %d val / full test\n", TRAIN_N, VAL_N)

    println("Loading data ...")
    BSON.@load joinpath(DATA, "fer_data.bson") X y y_int usage
    tr_pool = findall(==("Training"),    usage)
    va_pool = findall(==("PublicTest"),  usage)
    te_idx  = findall(==("PrivateTest"), usage)

    rng = MersenneTwister(SEED)
    tr_idx = tr_pool[randperm(rng, length(tr_pool))[1:min(TRAIN_N, length(tr_pool))]]
    va_idx = va_pool[randperm(rng, length(va_pool))[1:min(VAL_N,   length(va_pool))]]

    X_tr = X[:, :, :, tr_idx]; y_tr = y[:, tr_idx]
    X_va = X[:, :, :, va_idx]; y_va = y[:, va_idx]
    X_te = X[:, :, :, te_idx]; y_te = y[:, te_idx]
    @printf("  train: %s  val: %s  test: %s\n",
            size(X_tr), size(X_va), size(X_te))

    X = nothing; y = nothing; y_int = nothing; usage = nothing
    GC.gc()

    N_TRAIN = size(X_tr, 4)
    N_VAL   = size(X_va, 4)
    N_TEST  = size(X_te, 4)

    Random.seed!(SEED)
    model = build_model()
    opt   = Flux.setup(Adam(LR_INIT), model)

    # Warm-up (not timed)
    let xb = X_tr[:, :, :, 1:BS], yb = y_tr[:, 1:BS]
        gs = Flux.gradient(m -> Flux.logitcrossentropy(m(xb), yb), model)
        Flux.update!(opt, model, gs[1])
    end

    mask = zeros(Float32, 1, 1, 1, BS)
    perm = Vector{Int}(undef, N_TRAIN)

    mon = Monitor(); start_monitor!(mon)

    hist = Dict{String, Vector{Float64}}(
        "loss"                 => Float64[],
        "accuracy"             => Float64[],
        "val_loss"             => Float64[],
        "val_accuracy"         => Float64[],
        "epoch_time_s"         => Float64[],
        "lr"                   => Float64[],
        "epochs_since_improve" => Float64[],
    )

    best_val   = 0.0
    best_epoch = 0
    best_state = nothing
    epochs_since_improve = 0
    actual_epochs = 0

    @printf("\nTraining up to %d epochs (patience %d, cosine LR)\n", EPOCHS, PATIENCE)
    @printf("%s\n", "="^86)
    @printf("%-5s | %-8s %-8s | %-8s %-8s | %-8s | %-9s | %-4s\n",
            "ep", "t_loss", "t_acc%", "v_loss", "v_acc%", "time_s", "lr", "pat")
    @printf("%s\n", "-"^86)

    t_total = time()
    for ep in 1:EPOCHS
        actual_epochs = ep

        lr_t = cosine_lr(ep, EPOCHS)
        Flux.adjust!(opt, lr_t)

        t_ep = time()
        perm .= 1:N_TRAIN; shuffle!(perm)

        tl, ta = train_epoch!(model, opt, X_tr, y_tr, perm, BS, mask, N_TRAIN)
        vl, va = evaluate(model, X_va, y_va, BS)
        dt = time() - t_ep

        push!(hist["loss"],         tl)
        push!(hist["accuracy"],     ta)
        push!(hist["val_loss"],     vl)
        push!(hist["val_accuracy"], va)
        push!(hist["epoch_time_s"], dt)
        push!(hist["lr"],           Float64(lr_t))

        marker = ""
        if va > best_val
            best_val   = va
            best_epoch = ep
            best_state = deepcopy(Flux.state(model))
            epochs_since_improve = 0
            marker = "  ← best"
        else
            epochs_since_improve += 1
        end
        push!(hist["epochs_since_improve"], Float64(epochs_since_improve))

        @printf("%-5d | %-8.4f %-8.2f | %-8.4f %-8.2f | %-8.1f | %-9.2e | %-4d%s\n",
                ep, tl, ta*100, vl, va*100, dt, Float64(lr_t),
                epochs_since_improve, marker)

        if epochs_since_improve >= PATIENCE
            @printf("\n→ Early stopping at epoch %d.\n", ep)
            @printf("→ Best: epoch %d, val acc %.2f%%\n", best_epoch, best_val*100)
            break
        end
    end
    total = time() - t_total
    stop_monitor!(mon)

    @printf("%s\n", "="^86)
    @printf("Training done in %.1f min (%d epochs). Best val acc: %.2f%% at epoch %d\n",
            total/60, actual_epochs, best_val*100, best_epoch)

    # Restore best weights, evaluate on all splits
    Flux.loadmodel!(model, best_state)

    _, ta_best      = evaluate(model, X_tr, y_tr, BS)
    _, va_best      = evaluate(model, X_va, y_va, BS)
    te_loss, te_acc = evaluate(model, X_te, y_te, BS)

    @printf("\nFinal evaluation with best weights (epoch %d):\n", best_epoch)
    @printf("  train acc = %.2f%%\n", ta_best*100)
    @printf("  val   acc = %.2f%%\n", va_best*100)
    @printf("  test  acc = %.2f%%\n", te_acc*100)

    cm = per_class_confusion(model, X_te, y_te, BS)
    class_names = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

    @printf("\nPer-class test accuracy:\n")
    for i in 1:N_CLASSES
        acc = cm[i,i] / max(sum(cm[i,:]), 1)
        @printf("  %-9s %6.2f%%  (n=%d)\n", class_names[i], acc*100, sum(cm[i,:]))
    end

    # ---------- Save evidence ----------
    evidence = Dict{String,Any}(
        "lang"          => "Julia",
        "device"        => "CPU",
        "framework"     => "Flux $(pkgversion(Flux))",
        "config"        => Dict(
            "lr_init"=>Float64(LR_INIT), "lr_min"=>Float64(LR_MIN),
            "lr_schedule"=>"cosine", "batch"=>BS,
            "max_epochs"=>EPOCHS, "patience"=>PATIENCE,
            "actual_epochs"=>actual_epochs,
            "blas_threads"=>BLAS.get_num_threads()),
        "dataset"       => Dict(
            "train"=>N_TRAIN, "val"=>N_VAL, "test"=>N_TEST,
            "name"=>"FER-2013", "split"=>"seeded subset of official Usage column"),
        "best_epoch"      => best_epoch,
        "best_val_acc"    => best_val,
        "final_train_acc" => ta_best,
        "final_val_acc"   => va_best,
        "final_test_acc"  => te_acc,
        "final_test_loss" => te_loss,
        "total_time_s"    => total,
        "peak_rss_mb"     => mon.peak_rss_mb,
        "peak_cpu_pct"    => mon.peak_cpu_pct,
        "per_class_acc"   => Dict(class_names[i] => cm[i,i]/max(sum(cm[i,:]),1) for i in 1:N_CLASSES),
        "confusion_matrix" => cm,
        "history"         => hist,
    )

    open(joinpath(OUT, "training.json"), "w") do f
        JSON3.write(f, evidence)
    end

    open(joinpath(OUT, "training_history.csv"), "w") do io
        println(io, "epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_time_s,epochs_since_improve")
        for i in 1:actual_epochs
            @printf(io, "%d,%.6f,%.6f,%.6f,%.6f,%.8f,%.3f,%.0f\n",
                    i, hist["loss"][i], hist["accuracy"][i],
                    hist["val_loss"][i], hist["val_accuracy"][i],
                    hist["lr"][i],
                    hist["epoch_time_s"][i],
                    hist["epochs_since_improve"][i])
        end
    end

    open(joinpath(OUT, "environment.json"), "w") do f
        JSON3.write(f, Dict{String,Any}(
            "lang"         => "Julia",
            "device"       => "CPU",
            "julia"        => string(VERSION),
            "flux"         => string(pkgversion(Flux)),
            "blas_threads" => BLAS.get_num_threads(),
            "platform"     => string(Sys.KERNEL, "-", Sys.MACHINE),
        ))
    end

    println("\nSaved to $OUT/:")
    for f in sort(readdir(OUT))
        @printf("  %-30s %8.1f KB\n", f, filesize(joinpath(OUT,f))/1024)
    end
end

main()