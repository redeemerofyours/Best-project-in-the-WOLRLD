function estimate_HAR(RVs_df, train_ratio::Float64=0.8)
    RVs_df = na_HAR_data(RVs_df)

    train, val = train_val_split(RVs_df, train_ratio)
    model = lm(@formula(RV ~ RVd + RVw + RVm), train)

    train_preds = predict(model, train)
    val_preds = predict(model, val)
    return model, train_preds, val_preds
end

function TVP_HAR(data :: DataFrame;
                 bandwidth::Float64 = 0.1,
                 kernel::Function = epanechnikov,
                 length_scale::Int = 8)
    
    T = nrow(data)

    u_full = collect(1:T) ./ T
    beta0_hat = fill(NaN, T)
    phi_hat = fill(NaN, T, 3)

    Y = data.RV
    X = hcat(data.RVd, data.RVw, data.RVm)
    uY = u_full

    for j in 1:(T-1)   # j corresponds to time t=j+1
        u0 = uY[j]
        du = uY .- u0
        
        w = kernel.(du ./ bandwidth) ./ bandwidth
        idx = findall(w .> 0) # Indexy s nenulovou váhou
        
        if length(idx) < length_scale
            continue
        end
        
        Z = hcat(ones(length(idx)),
                 X[idx],
                 du[idx],
                 du[idx] .* X[idx])

        Yloc = Y[idx]

        wroot = sqrt.(w[idx])
        Ztilde = Z .* wroot
        Ytilde = Yloc .* wroot

        β = Ztilde \ Ytilde

        a0 = β[1]
        phi_vals= β[2:4]

        t_idx = j
        beta0_hat[t_idx] = a0
        phi_hat[t_idx, :] = phi_vals
    end

    beta_df = DataFrame(
        Date = data.Date,
        RV0=beta0_hat,
        RVd=phi_hat[:, 1],
        RVw=phi_hat[:, 2],
        RVm=phi_hat[:, 3]
        )

    return beta_df
end


