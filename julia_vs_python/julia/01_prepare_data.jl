"""
01_prepare_data.jl
Loads FER-2013, reshapes, normalizes, and saves to fer_data.bson.

Output: data/fer_data.bson containing:
  X         (48, 48, 1, N)  Float32, values in [0, 1]
  y         (7, N)          Float32, one-hot labels
  y_int     (N,)            Int32
  usage     (N,)            String, which split each row belongs to

Uses the same official FER-2013 split as the Python script.
"""

using CSV, DataFrames, BSON

# --- Paths ---------------------------------------------------------------
# @__DIR__ is ".../julia_vs_python/julia"  (folder of this script)
# dirname(@__DIR__) is ".../julia_vs_python"  (project root)
# So we only need ONE dirname to get the project root.
const ROOT = dirname(@__DIR__)
const DATA = joinpath(ROOT, "data")
const CSVF = joinpath(DATA, "fer2013.csv")
const OUTP = joinpath(DATA, "fer_data.bson")

println("Script folder:  ", @__DIR__)
println("Project root:   ", ROOT)
println("Looking for:    ", CSVF)
println()

isfile(CSVF) || error("Missing $CSVF")

# --- Load CSV ------------------------------------------------------------
println("Reading $CSVF")
t0 = time()
df = CSV.read(CSVF, DataFrame)
n = nrow(df)
println("  rows: $n")

# --- Parse pixels --------------------------------------------------------
println("Parsing pixels into 48x48x1 arrays ...")
X = zeros(Float32, 48, 48, 1, n)
y_int = zeros(Int32, n)
buf = Vector{Float32}(undef, 2304)

for i in 1:n
    parts = split(df.pixels[i], ' ')
    @inbounds for j in 1:2304
        buf[j] = parse(Float32, parts[j])
    end
    X[:, :, 1, i] .= reshape(buf, 48, 48) ./ 255.0f0
    y_int[i] = df.emotion[i]

    if i % 5000 == 0
        println("  $i/$n  ($(round(time() - t0, digits=1))s)")
    end
end

# --- One-hot encode (no Flux needed) -------------------------------------
println("Building one-hot labels ...")
y = zeros(Float32, 7, n)
for i in 1:n
    y[y_int[i] + 1, i] = 1.0f0
end
usage = String.(df.Usage)

# --- Save ----------------------------------------------------------------
println("Saving $OUTP ...")
BSON.@save OUTP X y y_int usage

# --- Report --------------------------------------------------------------
println()
println("Shapes:")
println("  X      ", size(X))
println("  y      ", size(y))
println("  y_int  ", size(y_int))
println("  usage  ", size(usage))

println()
println("Split sizes (official FER-2013):")
for s in ("Training", "PublicTest", "PrivateTest")
    cnt = count(==(s), usage)
    println("  $(rpad(s, 12)): $cnt")
end

println()
println("Class distribution (training):")
names = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
tr = usage .== "Training"
for (i, name) in enumerate(names)
    cnt = count(==(i-1), y_int[tr])
    println("  $(rpad(name, 10)): $cnt")
end

println()
println("Done in $(round(time() - t0, digits=1))s")