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

function train_val_split(data::DataFrame, train_ratio::Float64=0.8)
    n = nrow(data)
    train_size = Int(floor(n * train_ratio))
    train_data = data[1:train_size, :]
    val_data = data[train_size+1:end, :]
    return train_data, val_data
end


function plot_TVP_HAR_betas(beta_df::DataFrame, name ::String)
    plot(beta_df.Date, beta_df.RV0, label="Beta0 (Intercept)", linewidth=2)
    plot!(beta_df.Date, beta_df.RVd, label="Phi_d (Daily RV)", linewidth=2)
    plot!(beta_df.Date, beta_df.RVw, label="Phi_w (Weekly RV)", linewidth=2)
    plot!(beta_df.Date, beta_df.RVm, label="Phi_m (Monthly RV)", linewidth=2,
      title = name,
      xlabel="Date",
      xrotation=60,
      bottom_margin = 20px,
      left_margin = 20px,
      top_margin = 20px,
      ylabel="Hodnota parametru",
      legend=:bottomleft)
end

function forecasr_tvp_har_fixedcoeffs(y_hist::AbstractVector;
                                    c_last::Float64,
                                    phi_last_vec::AbstractVector,
                                    lags_vec::AbstractVector,
                                    horizon::Int)

    yhat = zeros(horizon)
    y_full = copy(y_hist)  # extend this with forecasts as we go

    for k in 1:horizon
        x_vec = zeros(length(lags_vec))
        for (i, lag) in enumerate(lags_vec)
            if lag == 1
                x_vec[i] = y_full[end]  # last available or forecasted y
            else
                # compute rolling average of last 'lag' observations
                x_vec[i] = mean(y_full[end-lag+1:end])
            end
        end

        # forecast next step
        y_next = c_last + dot(phi_last_vec, x_vec)
        yhat[k] = y_next

        # append forecast to history for next iteration
        push!(y_full, y_next)
    
    end

    return yhat
end

function oos_forecast_tvp_har_fixed_coeffs(y::DataFrame;
                             train_ratio ::Float64=0.8,
                             bandwidth::Float64=0.1,
                             kernel::Function=epanechnikov,
                             length_scale::Int=8,
                             horizons::Vector{Int}=[1],
                             lags::Vector{Int}=[1,5,22])

    T = length(y.Date)
    T_train = floor(Int, T * train_ratio)

    results = Dict{Int, Tuple{Vector{Int}, Vector{Float64}, Vector{Float64}}}()

    # Loop over forecast horizons
    for h in horizons
        time_axis = Int[]
        y_true = Float64[]
        y_pred = Float64[]

        # Loop over all forecast origins
        for t_origin in T_train:(T - h)
            # Estimate TV-HAR on history up to t_origin
            y_hist = copy(y[1:t_origin, :])
            betas = TVP_HAR(y_hist;
                            bandwidth=bandwidth,
                            kernel=kernel,
                            length_scale=length_scale)
                                        
                 
            

            c_last = betas.RV0[end-1]
            
            phi_last_vec = [
                            betas.RVd[end-1], # Poslední odhad phi_d
                            betas.RVw[end-1], # Poslední odhad phi_w
                            betas.RVm[end-1]  # Poslední odhad phi_m
                        ]
            
            # Recursive forecast for horizon h
            
            y_forecast = forecasr_tvp_har_fixedcoeffs(y_hist.RV;
                                                        c_last = c_last, 
                                                        phi_last_vec = phi_last_vec, 
                                                        lags_vec = lags, 
                                                        horizon = h)

            # Store results
            push!(time_axis, t_origin + h)          # index of true value
            push!(y_true, y[t_origin + h, :RV])         # actual future value
            push!(y_pred, y_forecast[end])         # forecasted value at horizon
        end

        results[h] = (time_axis, y_true, y_pred)
    end

    return results
end










function oos_forecast_tvp_har_LL(RVs_df::DataFrame;
                                 train_ratio::Float64= 0.8,
                                 bandwidth::Float64,
                                 kernel::Function,
                                 horizons::Vector{Int}=[1])

    T_total = nrow(RVs_df)
    
    T_train = floor(Int, T_total * train_ratio)
    @assert T_train < T_total "T_train musí být menší než celková délka dat."
    
    results = Dict{Int, NamedTuple}()

    for H in horizons
        
        y_true = Float64[] # Skutečné hodnoty volatility
        y_pred = Float64[] # Predikované hodnoty volatility
        
        for t in (T_train + H) : T_total
            
            train_end_idx = t - H
            
            if train_end_idx < 1
                continue
            end
            
            train_data = RVs_df[1:train_end_idx, :]
            
            beta0_hat, beta1_hat, beta2_hat, beta3_hat, u_full = TVP_HAR(
                train_data; 
                h=bandwidth, 
                kernel=kernel,
                min_n = 8
            )
            
            
            beta_last = [
                    beta0_hat[end], 
                    beta1_hat[end], 
                    beta2_hat[end], 
                    beta3_hat[end]
                    ]
            
            
            regressors_idx = train_end_idx 
            
            X_t = [1.0, RVs_df.RVd[regressors_idx], 
                       RVs_df.RVw[regressors_idx], 
                       RVs_df.RVm[regressors_idx]]
                       
            y_hat = dot(beta_last, X_t)
            
            y_true_t = RVs_df.RV[t]
            
            push!(y_true, y_true_t)
            push!(y_pred, y_hat)
        end
        
        results[H] = (y_true=y_true, y_pred=y_pred)
    end
    
    return results
end







function evaluate_HAR_oos_grid(y::DataFrame;
                               length_scale::Int,
                               lags::Vector{Int}=[1,5,22],
                               kernel_dict::Dict{Symbol,Function}=kernel_dict,
                               bandwidths::Vector{Float64}=[0.02,0.05,0.1,0.2],
                               horizons::Vector{Int}=[1])

    results = NamedTuple[]

    for (kname, kern) in kernel_dict
        for h_bw in bandwidths
            # Generate OOS forecasts using the TV-HAR pipeline
            oos = oos_forecast_tvp_har_fixed_coeffs(y;
                                      lags=lags,
                                      bandwidth = h_bw,
                                      kernel=kern,
                                      length_scale=length_scale,
                                      horizons=horizons)

    
            for H in horizons
                time_axis, yt, yh = oos[H]

                push!(results, (
                    kernel = kname,
                    h_bw   = h_bw,
                    horizon= H,
                    mse    = mse(yt, yh),
                    mae    = mae(yt, yh),
                    huber  = huber_loss(yt, yh; δ=0.5)
                ))
            end
        end
    end

    return results
end

text = println("Functions module loaded successfully.")