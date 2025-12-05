import Pkg

using DrWatson
@quickactivate

include(srcdir("separate_data_loading.jl"))

function estimate_HAR(RVs_df, train_ratio::Float64=0.8)
    predictors = HAR_regressors(RVs_df.RV)
    RVs_df = RVs_df[23:end, :]
    RVs_df.RVd = predictors[:, 1]
    RVs_df.RVw = predictors[:, 2]
    RVs_df.RVm = predictors[:, 3]

    train, val = train_val_split(RVs_df, train_ratio)
    model = lm(@formula(RV ~ RVd + RVw + RVm), train)

    train_preds = predict(model, train)
    val_preds = predict(model, val)
    return model, train_preds, val_preds
end

function estimate_HAR_Optim(RVs_df, method, train_ratio=0.8)
    predictors = HAR_regressors(RVs_df.RV)
    RVs_df = RVs_df[23:end, :]
    RVs_df.RVd = predictors[:, 1]
    RVs_df.RVw = predictors[:, 2]
    RVs_df.RVm = predictors[:, 3]

    train, val = train_val_split(RVs_df, train_ratio)

    loss_train(θ) = begin
        preds = θ[1] .+ θ[2] .* train.RVd .+ θ[3] .* train.RVw .+ θ[4] .* train.RVm
        return mean((train.RV .- preds) .^ 2)
    end

    params = optimize(loss_train, zeros(4), method()).minimizer
    return params
end