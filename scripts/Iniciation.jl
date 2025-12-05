import Pkg

using DrWatson
@quickactivate


Pkg.build("RCall")
using JLD2
using Missings
using Statistics
using CSV
using DataFrames
using Flux
using Optim
using Plots; gr()
using GLM
using StatsModels
using StatsBase
using IJulia
using Distributions
using ForwardDiff
using Optim
using MarketData
using YFinance
using ARCHModels
using Plots.PlotMeasures
using RollingFunctions
using TimeSeries
using CSVFiles
using StatsPlots
using Dates
using RCall
using LinearAlgebra, Printf,  Plots
using PrettyTables
using StateSpaceModels
using CUDA




# Load data
function load_data(file_path::String)
    column_names = [
        :Date, 
        :Time, 
        :Open, 
        :High, 
        :Low, 
        :Close, 
        :Volume
    ]

    data = CSV.read(
        file_path, 
        DataFrame, 
        delim=',',            
        ignorerepeated=true,
        header=column_names 
    )

    data = data[:, [:Date, :Time, :Close]]

    return data
end


# Calculate log-returns
function calculate_returns(data_df::DataFrame)
    returns = diff(log.(data_df.Close))
    data_df[:, :Returns] = [NaN; returns]
    return data_df[2:end, :]
end

# Calculate RV
function calculate_RV(returns_df::DataFrame)
    RVs = DataFrame(Date=String15[], RV=Float64[], RV_unadjusted=Float64[])
    for date in unique(returns_df.Date)
        daily_returns = returns_df[returns_df.Date .== date, :Returns]
        RV = sum(skipmissing(daily_returns .^ 2))
        push!(RVs, [date, 0.0, RV])
    end
    # Winsorize RVs at 99.8th percentile
    threshold = quantile(RVs.RV_unadjusted, 0.998)
    RVs.RV = [rv > threshold ? threshold : rv for rv in RVs.RV_unadjusted]
    println("Hodnota 99.8. percentilu (threshold) je: ", threshold)

    return RVs
end

function plot_RV(RVs_df::DataFrame)
    p1 = plot(
        1:nrow(RVs_df), 
        RVs_df.RV, 
        xlabel="Days", 
        ylabel="Realized Volatility (RV)", 
        title="Daily RVs", 
        legend=false,
        bottom_margin = 20px,
        left_margin = 20px,
        top_margin = 20px
        )

    p2 = plot(
        1:nrow(RVs_df), 
        RVs_df.RV_unadjusted, 
        xlabel="Days", 
        ylabel="Realized Volatility (RV)", 
        title="Daily Unadjusted RVs", 
        legend=false,
        bottom_margin = 20px,
        right_margin = 20px,
        top_margin = 20px
        )

    plot(p1, p2, layout=(1,2), size=(1200,800))
end


function train_val_split(data::DataFrame, train_ratio::Float64=0.8)
    n = nrow(data)
    train_size = Int(floor(n * train_ratio))
    train_data = data[1:train_size, :]
    val_data = data[train_size+1:end, :]
    return train_data, val_data
end

println("Iniciation.jl loaded successfully.")