"""
02_tune_cpu.jl — Julia (Flux) CPU tuning, matched to 02_tune_cpu.py.

- 5,000 train / 1,000 val subset, seed 42
- LR [5e-4, 1e-3] × BS [32, 64], 5 epochs
- Manual training via Flux.withgradient
- Manual augmentation: vertical flip (dims=1), matched to Python
- Metrics accumulated in Julia, no per-batch conversions
- Background monitor thread reading /proc/self/stat (Linux)
Output: results/julia_cpu/{tuning.json, tuning_summary.csv, environment.json}
"""

using Flux, BSON, JSON3, Printf, Random, Statistics, LinearAlgebra
using Base.Threads

BLAS.set_num_threads(4)

const ROOT = dirname(@__DIR__)
const DATA = joinpath(ROOT, "data")
const OUT  = joinpath(ROOT, "results", "julia_cpu")
mkpath(OUT)

# ---------- Config (MUST MATCH PYTHON) ----------
const LR_LIST = Float32[5f-4, 1f-3]
const BS_LIST = [32, 64]
const EPOCHS  = 5
const TRAIN_N = 5000
const VAL_N   = 1000
const SEED    = 42

println("Using CPU (BLAS threads = $(BLAS.get_num_threads()))")
@printf("Julia: %s  Flux: %s\n", VERSION, pkgversion(Flux))

# ---------- Monitor ----------
mutable struct Monitor
    peak_rss_mb::Float64
    peak_cpu_pct::Float64
    stop::Bool
    task::Union{Task,Nothing}
end
Monitor() = Monitor(0.0, 0.0, false, nothing)

# Read process CPU seconds from /proc/self/stat (fields 14 + 15, 100 Hz clock)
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

# ---------- Data ----------
println("Loading data ...")
BSON.@load joinpath(DATA, "fer_data.bson") X y y_int usage
tr_idx = findall(==("Training"),    usage)
va_idx = findall(==("PublicTest"),  usage)

rng = MersenneTwister(SEED)
tr_perm = randperm(rng, length(tr_idx))[1:TRAIN_N]
va_perm = randperm(rng, length(va_idx))[1:VAL_N]

X_tr = X[:, :, :, tr_idx[tr_perm]]; y_tr = y[:, tr_idx[tr_perm]]
X_va = X[:, :, :, va_idx[va_perm]]; y_va = y[:, va_idx[va_perm]]
@printf("  train: %s  val: %s\n", size(X_tr), size(X_va))

X = nothing; y = nothing; y_int = nothing; usage = nothing
GC.gc()

const N_TRAIN = size(X_tr, 4)
const N_VAL   = size(X_va, 4)

# ---------- Model ----------
function build_model()
    Chain(
        Conv((3,3), 1=>32,  relu; pad=SamePad()), MaxPool((2,2)),
        Conv((3,3), 32=>64, relu; pad=SamePad()), MaxPool((2,2)),
        Conv((3,3), 64=>128, relu; pad=SamePad()), BatchNorm(128), MaxPool((2,2)),
        Flux.flatten,
        Dense(4608 => 256, relu),
        Dropout(0.5f0),
        Dense(256 => 7),
    )
end

# ---------- Augmentation (view-based, partial-batch safe) ----------
@inline function augment!(xb::Array{Float32,4},
                          flipped::Array{Float32,4},
                          mask::Array{Float32,4})
    n = size(xb, 4)
    mask_v    = @view mask[:, :, :, 1:n]
    flipped_v = @view flipped[:, :, :, 1:n]
    rand!(mask_v)
    @inbounds flipped_v .= reverse(xb, dims=1)
    @inbounds xb .= ifelse.(mask_v .< 0.5f0, flipped_v, xb)
    return xb
end

# ---------- Train one epoch ----------
function train_epoch!(model, opt, X, Y, perm, bs, flipped, mask)
    ep_loss = 0.0; ep_correct = 0; n = 0
    @inbounds for i in 1:bs:N_TRAIN
        j = min(i + bs - 1, N_TRAIN)
        idx = @view perm[i:j]
        xb = X[:, :, :, idx]
        yb = Y[:, idx]

        augment!(xb, flipped, mask)

        (l, logits), gs = Flux.withgradient(model) do m
            out = m(xb)
            (Flux.logitcrossentropy(out, yb), out)
        end
        Flux.update!(opt, model, gs[1])

        nb = size(xb, 4)
        ep_loss    += Float64(l) * nb
        ep_correct += sum(argmax(logits, dims=1) .== argmax(yb, dims=1))
        n += nb
    end
    return ep_loss / n, ep_correct / n
end

# ---------- Validate ----------
function validate(model, X, Y, bs)
    Flux.testmode!(model, true)    # in-place, no reassign
    vl = 0.0; va_c = 0; n = 0
    @inbounds for i in 1:bs:N_VAL
        j = min(i + bs - 1, N_VAL)
        xb = X[:, :, :, i:j]
        yb = Y[:, i:j]
        out = model(xb)
        vl   += Float64(Flux.logitcrossentropy(out, yb)) * size(xb, 4)
        va_c += sum(argmax(out, dims=1) .== argmax(yb, dims=1))
        n    += size(xb, 4)
    end
    Flux.testmode!(model, false)
    return vl / n, va_c / n
end

# ---------- Grid ----------
GRID = [(lr, bs) for lr in LR_LIST for bs in BS_LIST]
@printf("\nGrid: %d configs × %d epochs  (%d train / %d val)\n",
        length(GRID), EPOCHS, TRAIN_N, VAL_N)
for (lr, bs) in GRID
    @printf("  LR=%g  BS=%d\n", lr, bs)
end

all_results = Vector{Dict{String,Any}}()

for (ci, (lr, bs)) in enumerate(GRID)
    println("\n[$ci/$(length(GRID))] LR=$lr  BS=$bs")
    Random.seed!(SEED)

    model = build_model()
    opt   = Flux.setup(Adam(Float32(lr)), model)

    # Warm-up (not timed)
    let xb = X_tr[:, :, :, 1:bs], yb = y_tr[:, 1:bs]
        gs = Flux.gradient(m -> Flux.logitcrossentropy(m(xb), yb), model)
        Flux.update!(opt, model, gs[1])
    end

    flipped = similar(X_tr[:, :, :, 1:bs])
    mask    = zeros(Float32, 1, 1, 1, bs)
    perm    = Vector{Int}(undef, N_TRAIN)

    mon = Monitor(); start_monitor!(mon)

    hist_loss=Float64[]; hist_acc=Float64[]
    hist_vloss=Float64[]; hist_vacc=Float64[]; hist_time=Float64[]
    best_val = 0.0; best_vl = 0.0; best_ep = 1

    t_total = time()
    for ep in 1:EPOCHS
        t_ep = time()
        perm .= 1:N_TRAIN; shuffle!(perm)

        tl, ta = train_epoch!(model, opt, X_tr, y_tr, perm, bs, flipped, mask)
        vl, va = validate(model, X_va, y_va, bs)

        dt = time() - t_ep
        push!(hist_loss, tl); push!(hist_acc, ta)
        push!(hist_vloss, vl); push!(hist_vacc, va)
        push!(hist_time, dt)

        if va > best_val
            best_val = va; best_vl = vl; best_ep = ep
        end

        @printf("  ep %d | tl=%.4f ta=%.2f%% | vl=%.4f va=%.2f%% | %.1fs\n",
                ep, tl, ta*100, vl, va*100, dt)
    end
    total = time() - t_total
    stop_monitor!(mon)

    push!(all_results, Dict{String,Any}(
        "lang"            => "Julia",
        "device"          => "CPU",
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
        "peak_gpu_mib"    => 0.0,
        "history" => Dict(
            "loss"         => hist_loss,
            "accuracy"     => hist_acc,
            "val_loss"     => hist_vloss,
            "val_accuracy" => hist_vacc,
            "epoch_time_s" => hist_time,
        ),
    ))

    @printf("  → best val=%.2f%%  avg epoch=%.1fs  RSS=%.0fMB  CPU=%.0f%%\n",
            best_val*100, mean(hist_time), mon.peak_rss_mb, mon.peak_cpu_pct)

    model = nothing; opt = nothing; flipped = nothing; mask = nothing; perm = nothing
    GC.gc()
end

sort!(all_results, by = r -> -r["best_val_acc"])

open(joinpath(OUT, "tuning.json"), "w") do f
    JSON3.write(f, all_results)
end

open(joinpath(OUT, "tuning_summary.csv"), "w") do io
    println(io, "lr,batch,best_val_acc,best_val_loss,best_epoch," *
                "total_time_s,avg_epoch_s,peak_rss_mb,peak_cpu_pct,peak_gpu_mib")
    for r in all_results
        @printf(io, "%.4g,%d,%.4f,%.4f,%d,%.1f,%.2f,%.1f,%.1f,0.0\n",
                r["lr"], r["batch"],
                r["best_val_acc"], r["best_val_loss"], r["best_epoch"],
                r["total_time_s"], r["avg_epoch_s"],
                r["peak_rss_mb"], r["peak_cpu_pct"])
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

best = all_results[1]
@printf("\nBest config: LR=%g  BS=%d  val=%.2f%%\n",
        best["lr"], best["batch"], best["best_val_acc"]*100)
println("Saved to $OUT/")