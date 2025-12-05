using TimeSeries

function calculate_rolling_volatility(log_returns::TimeArray, window::Int=20)
    return moving(std, log_returns, window)
end

function create_summary_statistics(ta::TimeArray)

    data_matrix = values(ta) 
    data_vector = data_matrix[:, 1]

    clean_data = filter(!isnan, data_vector)

    stats = Dict(
        "N" => length(clean_data),
        "Mean" => mean(clean_data),
        "Std Dev" => std(clean_data),
        "Min" => minimum(clean_data),
        "Max" => maximum(clean_data),
        "Median" => median(clean_data),
        "Skewness" => skewness(clean_data),
        "Kurtosis" => kurtosis(clean_data) + 3 
    )
    

    df = DataFrame(Statistics = collect(keys(stats)), Value = collect(values(stats)))

    df[2:end, :Value] = round.(df[2:end, :Value], digits=4)
    
    return df
end

""" Create HAR regressors """
function HAR_regressors(data0)

    RVd = data0[22:end-1] # days
    RVw = zeros(length(RVd)) # weeks
    for i in 22:(length(data0)-1)
       temp = 0
       for h in 0:4
           temp = temp + data0[i-h]
       end
       RVw[i-21]= temp / 5
    end
    
    RVm = zeros(length(RVd)) # months
    for i in 22:(length(data0)-1) 
       temp = 0
       for h in 0:21
           temp = temp + data0[i-h]
       end
       RVm[i-21] = temp / 22;
    end

    return [RVd RVw RVm]
end

function na_HAR_data(data :: DataFrame)
    predictors = HAR_regressors(data.RV)
    data = data[23:end, :]

    data.RVd = predictors[:, 1]
    data.RVw = predictors[:, 2]
    data.RVm = predictors[:, 3]

    return data
    
end

text = println("Functions module loaded successfully.")