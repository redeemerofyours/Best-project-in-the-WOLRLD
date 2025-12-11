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


text = println("Kernely a penalizace module loaded successfully.")