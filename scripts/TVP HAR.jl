
import Pkg

using DrWatson
@quickactivate

include(srcdir("separate_data_loading.jl"))
include(scriptsdir("functions_lecture7.jl"))


# ==========================================================
# 1) Kernels
# ==========================================================
"""
Epanechnikov kernel (compact support [-1,1]).
Default kernel in many TVLM lectures.
"""
epanechnikov(u) = abs(u) <= 1 ? 0.75 * (1 - u^2) : 0.0

"""
Uniform / rectangular kernel.
"""
uniform_kernel(u) = abs(u) <= 1 ? 0.5 : 0.0

"""
Triangular kernel.
"""
triangular_kernel(u) = abs(u) <= 1 ? (1 - abs(u)) : 0.0

"""
Gaussian kernel (infinite support).
"""
gaussian_kernel(u) = pdf(Normal(0, 1), u)

"""
Dictionary of kernels for easy grid evaluation.
"""
kernel_dict = Dict(
    :epanechnikov => epanechnikov,
    :uniform      => uniform_kernel,
    :triangular   => triangular_kernel,
    :gaussian     => gaussian_kernel
)


# ==========================================================
# 2) Loss functions
# ==========================================================
mse(y, yhat) = mean((yhat .- y).^2)
mae(y, yhat) = mean(abs.(yhat .- y))


"""
Huber loss (mean), robust to outliers.
δ controls the switch from quadratic to linear.
"""
function huber_loss(y, yhat; δ=0.5)
    r = yhat .- y
    small = abs.(r) .<= δ
    ℓ = ifelse.(small, 0.5 .* r.^2, δ .* (abs.(r) .- 0.5*δ))
    mean(ℓ)
end


# ==========================================================

function tvp_har_locallinear(RVs_df::DataFrame;
                             h::Float64=0.1,
                             kernel::Function=epanechnikov,
                             min_n::Int=8)
                             


    train = RVs_df

    T = nrow(train) # Celková délka dat
    @assert T > 4 "Potřebujeme více než 4 pozorování pro robustní odhad."
    
    # 1. Příprava dat
    
    # Předpokládáme, že RVs_df obsahuje sloupce: RV, RVd, RVw, RVm
    
    # u_full (Time index, normalizovaný na [0, 1])
    u_full = collect(1:T) ./ T
    
    # Inicializace pro 4 odhadované parametry (intercept a 3 regresory)
    beta0_hat = fill(NaN, T)
    beta1_hat = fill(NaN, T) # RVd koeficient
    beta2_hat = fill(NaN, T) # RVw koeficient
    beta3_hat = fill(NaN, T) # RVm koeficient
    
    # Využíváme všechna data, protože DataFrame již obsahuje připravené RV_t a RV_{t-k}
    # Tvé HAR regrese pracují s daty [23:end, :], takže předpokládáme, že RVs_df
    # už je upravené a obsahuje všechny potřebné sloupce.


    Y = train.RV

    # Matice regresorů (Náš X ve TV-AR(1) byl pouze y[t-1], zde je to [RVd, RVw, RVm])
    X = hcat(train.RVd, train.RVw, train.RVm)
    
    # Normalizovaný časový index pro Y (všechny řádky)
    uY = u_full
    
    # 2. Lokální lineární regrese v každém bodě 'j'
    
    for j in 1:T
        u0 = uY[j]
        du = uY .- u0 # Časová vzdálenost od bodu u0
        
        # Jádrové váhy (kernel weights)
        w = kernel.(du ./ h) ./ h
        idx = findall(w .> 0) # Indexy s nenulovou váhou
        
        if length(idx) < min_n
            continue
        end
        
        
        # Lokální lineární návrhová matice (Local Linear Design Matrix)
        # Model je: RV = [β₀ + β₁*RVd + β₂*RVw + β₃*RVm] + [γ₀*du + γ₁*du*RVd + ...]
        
        # Z₀: Regresory (konstanta, RVd, RVw, RVm)
        Z0 = hcat(ones(length(idx)), 
                  X[idx, :]) # X[idx, :] je matice s RVd, RVw, RVm pro aktuální indexy
        
        # Z₁: Interakční členy (Regresory * du)
        # Intercept * du
        du_vec = du[idx]
        Z1 = hcat(du_vec, 
                  du_vec .* X[idx, 1], # du * RVd
                  du_vec .* X[idx, 2], # du * RVw
                  du_vec .* X[idx, 3]) # du * RVm
        
        # Kompletní návrhová matice Z = [Z₀ | Z₁]
        Z = hcat(Z0, Z1) # Z má rozměr N x 8 (4 parametry + 4 interakce)
        Yloc = Y[idx]
        
        # 3. Vážená metoda nejmenších čtverců (WLS)
        
        wroot = sqrt.(w[idx])
        
        # Ztilde a Ytilde
        # Ztilde (N x 8) je Z násobená odmocninou váhy na každém řádku
        Ztilde = Z .* wroot
        Ytilde = Yloc .* wroot
        
        # Odhad: β = (Z'W Z)⁻¹ Z'W Y, zde řešeno jako Ztilde \ Ytilde
        β_all = Ztilde \ Ytilde
        
        # Koeficienty v bodě u₀ jsou první 4 parametry (a₀, b₀, c₀, d₀)
        # Ostatní 4 parametry (a₁, b₁, c₁, d₁) jsou slope parametry, které ignorujeme
        beta0, beta1, beta2, beta3 = β_all[1:4] 
        
        # 4. Uložení odhadů
        t_idx = j
        beta0_hat[t_idx] = beta0
        beta1_hat[t_idx] = beta1
        beta2_hat[t_idx] = beta2
        beta3_hat[t_idx] = beta3
    end
    
    return beta0_hat, beta1_hat, beta2_hat, beta3_hat, u_full
end

# ==========================================================


function oos_forecast_tvp_har_LL(RVs_df::DataFrame;
                                 train_ratio::Float64= 0.8,
                                 h_bw::Float64,
                                 kernel::Function,
                                 horizons::Vector{Int}=[1])
                                 


    # Celková délka dat
    T_total = nrow(RVs_df)
    
    T_train = floor(Int, T_total * train_ratio)
    # Ověření, že trénovací sada není příliš malá
    @assert T_train < T_total "T_train musí být menší než celková délka dat."
    
    # Inicializace slovníku pro ukládání výsledků pro každý horizont H
    # Klíč: horizont H (Int), Hodnota: NamedTuple s y_true a y_pred
    results = Dict{Int, NamedTuple}()

    # Smyčka přes všechny požadované horizonty predikce H
    for H in horizons
        
        # Incializace vektorů pro aktuální horizont H
        time_axis = Int[]  # Časové indexy predikcí
        y_true = Float64[] # Skutečné hodnoty volatility
        y_pred = Float64[] # Predikované hodnoty volatility
        
        # Smyčka pro posuvné predikční okno
        # Začínáme po T_train. Jde o index t, který budeme predikovat (y_t)
        # Predikce y_t se provádí na základě dat známých do t-H
        for t in (T_train + H) : T_total
            
            # 1. Definice trénovacího okna (Údaje známé do času t-H)
            # Trénujeme na datech od 1 do t-H (pro predikci y_t)
            train_end_idx = t - H
            
            # Kontrola, zda okno stále existuje
            if train_end_idx < 1
                # To by nemělo nastat, pokud je T_train rozumné, ale pro jistotu
                continue
            end
            
            # Vytvoření trénovacího DataFramu pro dané okno
            train_data = RVs_df[1:train_end_idx, :]
            
            # 2. Odhad parametrů (β_hat) na trénovacím okně
            # Tady se volá tvoje LL funkce!
            beta0_hat, beta1_hat, beta2_hat, beta3_hat, u_full = tvp_har_locallinear(
                train_data; 
                h=h_bw, 
                kernel=kernel,
                min_n = 8
            )
            
            # 3. Extrakce a příprava pro predikci
            
            # Získání posledního odhadu koeficientů (v čase t-H)
            # To jsou koeficienty, které použijeme pro predikci do budoucnosti (y_t)
            # β_hat_matrix je 4 x T_train_end_idx. Poslední sloupec je aktuální odhad.
            beta_last = [
                    beta0_hat[end], 
                    beta1_hat[end], 
                    beta2_hat[end], 
                    beta3_hat[end]
                    ]
            
            # Získání regresorů pro predikci y_t
            # Regresory pro y_t jsou dostupné (známé) k datu t-H
            
            # Index v plném DataFramu (RVs_df) pro regresory (t-H)
            regressors_idx = train_end_idx 
            
            # Regresory jsou: (1, RVd_{t-H}, RVw_{t-H}, RVm_{t-H})
            # Vytvoříme řádek matice X (včetně interceptu)
            X_t = [1.0, RVs_df.RVd[regressors_idx], 
                       RVs_df.RVw[regressors_idx], 
                       RVs_df.RVm[regressors_idx]]
                       
            # 4. Výpočet predikce (y_pred)
            # Predikce je skalární součin koeficientů a regresorů: y_hat = β_last' * X_t
            y_hat = dot(beta_last, X_t)
            
            # 5. Uložení výsledků
            
            # Skutečná hodnota volatility v čase t
            y_true_t = RVs_df.RV[t]
            
            push!(y_true, y_true_t)
            push!(y_pred, y_hat)
        end
        
        # Uložení výsledků pro daný horizont H
        results[H] = (y_true=y_true, y_pred=y_pred)
    end
    
    return results
end

# ==========================================================


function evaluate_TVP_HAR_oos_grid(RVs_df::DataFrame; # Změna vstupu: DataFrame místo vektoru
                                   train_ratio::Float64=0.8,
                                   kernel_dict::Dict{Symbol,Function}=kernel_dict,
                                   bandwidths::Vector{Float64}=[0.02, 0.05, 0.10, 0.20],
                                   horizons::Vector{Int}=[1])

    # Použijeme NamedTuple jako základ pro strukturu výsledků
    results = NamedTuple[]

    # Iterace přes různé typy jader (kernel)
    for (kname, kern) in kernel_dict
        
        # Iterace přes různou šířku pásma (bandwidths)
        for h_bw in bandwidths
            
            # 1. Spuštění Out-of-Sample (OOS) předpovědi pro TVP-HAR
            # Tady předpokládáme existenci nové OOS funkce.
            oos = oos_forecast_tvp_har_LL(
                RVs_df; 
                train_ratio = train_ratio, 
                h_bw=h_bw, 
                kernel=kern, 
                horizons=horizons
            )
            
            # 2. Vyhodnocení výsledků pro každý predikční horizont
            for H in horizons
                # Extrakce skutečných a predikovaných hodnot pro horizont H
                # (Předpokládáme stejnou strukturu výstupu jako u TV-AR1)
                yt = oos[H].y_true
                yh = oos[H].y_pred

                # Přidání výsledků do seznamu
                push!(results, (
                    kernel  = kname,
                    h_bw    = h_bw,
                    horizon = H,
                    mse     = mse(yt, yh),
                    mae     = mae(yt, yh),
                    huber   = huber_loss(yt, yh; δ=0.5)
                ))
            end
        end
    end

    return results
end

# # ==========================================================
# function pick_best_tvp_har_params(results; criterion::Symbol=:mse)
    
#     # Kritérum pro výběr (např. :mse, :mae, :huber)
#     crit = criterion
    
#     # 1. Najde všechny unikátní predikční horizonty (H)
#     horizons = unique([r.horizon for r in results])
    
#     # Inicializuje slovník pro uložení nejlepších výsledků pro každý horizont
#     best = Dict{Int,NamedTuple}()

#     # 2. Iteruje přes každý horizont H
#     for H in horizons
#         # Vybere jen výsledky pro aktuální horizont H
#         sub = filter(r -> r.horizon == H, results)
        
#         # 3. Najde index (idx) řádku s minimální hodnotou kritéria (crit)
#         # Používá getfield(r, crit) pro získání hodnoty z NamedTuple
#         idx = argmin([getfield(r, crit) for r in sub])
        
#         # 4. Uloží nejlepší nalezenou NamedTuple do slovníku
#         best[H] = sub[idx]
#     end
    
#     # Vrátí slovník, kde klíčem je horizont H a hodnotou je nejlepší kombinace (h, kernel)
#     return best
# end



# # ==========================================================
# tvp_har_results = evaluate_TVP_HAR_oos_grid(
#     DAX_data; 
#     T_train=T_train,
#     kernel_dict=kernel_dict,
#     bandwidths=bandwidths,
#     horizons=[1, 5, 22] # Typické horizonty: 1 den, 1 týden (5 dní), 1 měsíc (22 dní)
# )

# println("TVP HAR.jl loaded successfully.")

