# convert_csv_to_bson.jl
using CSV, DataFrames, Flux, BSON

println("Reading fer2013.csv ...")
df = CSV.read("fer2013.csv", DataFrame)
n = nrow(df)
println("Rows: ", n)

X = zeros(Float32, 48, 48, 1, n)

println("Reshaping and normalizing pixels ...")
for i in 1:n
    px = parse.(Float32, split(df.pixels[i], ' '))
    X[:, :, 1, i] = reshape(px, 48, 48) ./ 255.0f0
end

println("One-hot encoding labels ...")
y = Flux.onehotbatch(df.emotion .+ 1, 1:7)

println("Computing train/val/test splits ...")
train_idx = findall(df.Usage .== "Training")
val_idx   = findall(df.Usage .== "PublicTest")
test_idx  = findall(df.Usage .== "PrivateTest")

println("Saving fer_data.bson ...")
BSON.@save "fer_data.bson" X y train_idx val_idx test_idx

println("Done.")
println("Train: ", length(train_idx))
println("Val:   ", length(val_idx))
println("Test:  ", length(test_idx))