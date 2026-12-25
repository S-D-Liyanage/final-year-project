"""
02_tune_gpu.jl — Julia GPU tuning, matched to 02_tune_gpu.py.
"""

using CUDA, cuDNN
CUDA.functional() || error("CUDA is not functional")
CUDA.allowscalar(true)
CUDA.math_mode!(CUDA.FAST_MATH)

using Flux, BSON, JSON3, Printf, Random, Statistics, LinearAlgebra
using Base.Threads

BLAS.set_num_threads(4)

const ROOT = dirname(@__DIR__)
const DATA = joinpath(ROOT, "data")
const OUT  = joinpath(ROOT, "results", "julia_gpu")
mkpath(OUT)

const LR_LIST = Float32[5f-4, 1f-3]
const BS_LIST = [16, 32, 64]
const EPOCHS  = 8

const GPU_NAME = CUDA.name(CUDA.device())
@printf("Using GPU: %s\n", GPU_NAME)
@printf("CUDA runtime: %s  Driver: %s\n",
        CUDA.runtime_version(), CUDA.driver_version())
@printf("cuDNN: %d\n", cuDNN.cudnnGetVersion())
@printf("Free VRAM: %.0f MiB\n", CUDA.free_memory() / 2^20)

# ---------- Monitor ----------
mutable struct Monitor
    peak_rss_mb::Float64
    peak_cpu_pct::Float64
    peak_gpu_mib::Float64
    stop::Bool
    task::Union{Task,Nothing}
end
Monitor() = Monitor(0.0, 0.0, 0.0, false, nothing)

_cpu_time() = try
    Base.Libc.clock()
catch
    0.0
end

function _monitor_loop(m::Monitor)
    last_cpu = _cpu_time(); last_t = time()
    while !m.stop
        try
            m.peak_rss_mb  = max(m.peak_rss_mb,  Sys.maxrss() / 1024 / 1024)
            m.peak_gpu_mib = max(m.peak_gpu_mib, CUDA.used_memory() / 2^20)
            cpu_now = _cpu_time(); t_now = time()
            if cpu_now > 0
                cpu_pct = (cpu_now - last_cpu) / max(t_now - last_t, 1e-6) * 100.0
                m.peak_cpu_pct = max(m.peak_cpu_pct, cpu_pct)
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

# ---------- Data ----------
println("Loading data ...")
BSON.@load joinpath(DATA, "fer_data.bson") X y y_int usage
tr_idx = findall(==("Training"),    usage)
va_idx = findall(==("PublicTest"),  usage)

X_tr = X[:, :, :, tr_idx]; y_tr = y[:, tr_idx]
X_va = X[:, :, :, va_idx]; y_va = y[:, va_idx]
@printf("  train: %s  val: %s\n", size(X_tr), size(X_va))

X_tr_g = CuArray(X_tr); y_tr_g = CuArray(y_tr)
X_va_g = CuArray(X_va); y_va_g = CuArray(y_va)
CUDA.synchronize()

X = nothing; y = nothing; y_int = nothing; usage = nothing
GC.gc()
@printf("Data on GPU. Free VRAM: %.0f MiB\n", CUDA.free_memory() / 2^20)

const N_TRAIN = size(X_tr_g, 4)
const N_VAL   = size(X_va_g, 4)

# ---------- Model ----------
function build_model()
    Chain(
        Conv((3,3), 1=>32,  relu; pad=SamePad()), MaxPool((2,2)),
        Conv((3,3), 32=>64, relu; pad=SamePad()), MaxPool((2,2)),
        Conv((3,3), 64=>128, relu; pad=SamePad()), BatchNorm(128), MaxPool((2,2)),
        Flux.flatten,
        Dense(4608 => 256, relu),
        Dropout(0.5f0; rng=CUDA.RNG()),
        Dense(256 => 7),
    )
end

# ---------- Augmentation ----------
function augment!(xb::CuArray, flipped::CuArray, mask::CuArray)
    n = size(xb, 4)
    mask_v    = view(mask,    :, :, :, 1:n)
    flipped_v = view(flipped, :, :, :, 1:n)
    CUDA.rand!(mask_v)
    flipped_v .= reverse(xb, dims=1)
    xb .= ifelse.(mask_v .< 0.5f0, flipped_v, xb)
    return xb
end

# ---------- Train ----------
function train_epoch!(model, opt, X, Y, perm, bs, flipped, mask)
    ep_loss_gpu    = CUDA.zeros(Float32)
    ep_correct_gpu = CUDA.zeros(Int32)
    n = 0
    for i in 1:bs:N_TRAIN
        j = min(i + bs - 1, N_TRAIN)
        idx = @view perm[i:j]
        xb = X[:, :, :, idx]
        yb = Y[:, idx]

        augment!(xb, flipped, mask)

        (l, logits), gs = Flux.withgradient(m -> begin
            out = m(xb)
            (Flux.logitcrossentropy(out, yb), out)
        end, model)
        Flux.update!(opt, model, gs[1])

        ep_loss_gpu    .+= l * size(xb, 4)
        ep_correct_gpu .+= sum(argmax(logits, dims=1) .== argmax(yb, dims=1))
        n += size(xb, 4)
    end
    CUDA.@allowscalar begin
        return Float64(ep_loss_gpu[1]) / n, Float64(ep_correct_gpu[1]) / n
    end
end

# ---------- Validate ----------
function validate(model, X, Y, bs)
    model = Flux.testmode!(model, true)
    vl_gpu = CUDA.zeros(Float32)
    va_gpu = CUDA.zeros(Int32)
    n = 0
    for i in 1:bs:N_VAL
        j = min(i + bs - 1, N_VAL)
        xb = X[:, :, :, i:j]
        yb = Y[:, i:j]
        out = model(xb)
        vl_gpu .+= Flux.logitcrossentropy(out, yb) * size(xb, 4)
        va_gpu .+= sum(argmax(out, dims=1) .== argmax(yb, dims=1))
        n += size(xb, 4)
    end
    model = Flux.testmode!(model, false)
    CUDA.@allowscalar begin
        return Float64(vl_gpu[1]) / n, Float64(va_gpu[1]) / n
    end
end

# ---------- Grid ----------
GRID = [(lr, bs) for lr in LR_LIST for bs in BS_LIST]
@printf("\nGrid: %d configs × %d epochs\n", length(GRID), EPOCHS)
for (lr, bs) in GRID
    @printf("  LR=%g  BS=%d\n", lr, bs)
end

all_results = Vector{Dict{String,Any}}()

for (ci, (lr, bs)) in enumerate(GRID)
    println("\n[$ci/$(length(GRID))] LR=$lr  BS=$bs")
    Random.seed!(42)

    model = Flux.fmap(x -> x isa AbstractArray ? CuArray(x) : x, build_model())
    opt   = Flux.setup(Adam(Float32(lr)), model)

    let xb = X_tr_g[:, :, :, 1:bs], yb = y_tr_g[:, 1:bs]
        gs = Flux.gradient(m -> Flux.logitcrossentropy(m(xb), yb), model)
        Flux.update!(opt, model, gs[1])
        CUDA.synchronize()
    end

    flipped = similar(X_tr_g[:, :, :, 1:bs])
    mask    = CUDA.zeros(Float32, 1, 1, 1, bs)
    perm    = Vector{Int}(undef, N_TRAIN)

    mon = Monitor(); start_monitor!(mon)

    hist_loss=Float64[]; hist_acc=Float64[]
    hist_vloss=Float64[]; hist_vacc=Float64[]; hist_time=Float64[]
    best_val = 0.0; best_vl = 0.0; best_ep = 1

    t_total = time()
    for ep in 1:EPOCHS
        t_ep = time()
        perm .= 1:N_TRAIN; shuffle!(perm)

        tl, ta = train_epoch!(model, opt, X_tr_g, y_tr_g, perm, bs, flipped, mask)
        vl, va = validate(model, X_va_g, y_va_g, bs)

        CUDA.synchronize()
        dt = time() - t_ep

        push!(hist_loss, tl); push!(hist_acc, ta)
        push!(hist_vloss, vl); push!(hist_vacc, va)
        push!(hist_time, dt)

        if va > best_val
            best_val = va; best_vl = vl; best_ep = ep
        end

        @printf("  ep %d | tl=%.4f ta=%.2f%% | vl=%.4f va=%.2f%% | %.1fs | %4.0f MiB\n",
                ep, tl, ta*100, vl, va*100, dt, CUDA.used_memory()/2^20)
    end
    total = time() - t_total
    stop_monitor!(mon)

    push!(all_results, Dict{String,Any}(
        "lang"            => "Julia",
        "device"          => "GPU",
        "gpu_name"        => GPU_NAME,
        "config_id"       => ci,
        "lr"              => Float64(lr),
        "batch"           => bs,
        "epochs"          => EPOCHS,
        "best_val_acc"    => best_val,
        "best_val_loss"   => best_vl,
        "best_epoch"      => best_ep,
        "final_train_acc" => hist_acc[end],
        "final_val_acc"   => hist_vacc[end],
        "total_time_s"    => total,
        "avg_epoch_s"     => mean(hist_time),
        "peak_rss_mb"     => mon.peak_rss_mb,
        "peak_cpu_pct"    => mon.peak_cpu_pct,
        "peak_gpu_mib"    => mon.peak_gpu_mib,
        "history" => Dict(
            "loss"         => hist_loss,
            "accuracy"     => hist_acc,
            "val_loss"     => hist_vloss,
            "val_accuracy" => hist_vacc,
            "epoch_time_s" => hist_time,
        ),
    ))

    @printf("  → best val=%.2f%%  avg epoch=%.1fs  RSS=%.0fMB  CPU=%.0f%%  GPU=%.0fMiB\n",
            best_val*100, mean(hist_time), mon.peak_rss_mb,
            mon.peak_cpu_pct, mon.peak_gpu_mib)

    model = nothing; opt = nothing; flipped = nothing; mask = nothing; perm = nothing
    GC.gc(); CUDA.reclaim(); CUDA.synchronize()
end

sort!(all_results, by = r -> -r["best_val_acc"])

open(joinpath(OUT, "tuning.json"), "w") do f
    JSON3.write(f, all_results)
end

open(joinpath(OUT, "tuning_summary.csv"), "w") do io
    println(io, "lr,batch,best_val_acc,best_val_loss,best_epoch," *
                "total_time_s,avg_epoch_s,peak_rss_mb,peak_cpu_pct,peak_gpu_mib")
    for r in all_results
        @printf(io, "%.4g,%d,%.4f,%.4f,%d,%.1f,%.2f,%.1f,%.1f,%.1f\n",
                r["lr"], r["batch"],
                r["best_val_acc"], r["best_val_loss"], r["best_epoch"],
                r["total_time_s"], r["avg_epoch_s"],
                r["peak_rss_mb"], r["peak_cpu_pct"], r["peak_gpu_mib"])
    end
end

open(joinpath(OUT, "environment.json"), "w") do f
    JSON3.write(f, Dict{String,Any}(
        "lang"         => "Julia",
        "device"       => "GPU",
        "gpu_name"     => GPU_NAME,
        "julia"        => string(VERSION),
        "flux"         => string(pkgversion(Flux)),
        "cuda"         => string(pkgversion(CUDA)),
        "cudnn"        => string(cuDNN.cudnnGetVersion()),
        "blas_threads" => BLAS.get_num_threads(),
        "platform"     => string(Sys.KERNEL, "-", Sys.MACHINE),
    ))
end

best = all_results[1]
@printf("\nBest config: LR=%g  BS=%d  val=%.2f%%\n",
        best["lr"], best["batch"], best["best_val_acc"]*100)
println("Saved to $OUT/")