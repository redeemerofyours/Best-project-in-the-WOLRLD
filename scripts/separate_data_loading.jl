import Pkg

using DrWatson
@quickactivate


include(srcdir("Iniciation.jl"))

function DAX_data_loading()
    DAX_data = calculate_RV(calculate_returns(load_data(datadir("exp_raw", "DAX.txt"))))
    date_format = dateformat"m/d/y"
    DAX_data.Date_Parsed = Dates.Date.(DAX_data.Date, date_format)
    DAX_data = DAX_data[
    (DAX_data.Date_Parsed .>= Date(2015, 1, 1)) .& (DAX_data.Date_Parsed .<= Date(2025, 1, 3)), 
    : ] 
    return DAX_data
end

function CAC_data_loading()
    CAC_data = calculate_RV(calculate_returns(load_data(datadir("exp_raw", "CAC.txt"))))
    date_format = dateformat"m/d/y"
    CAC_data.Date_Parsed = Dates.Date.(CAC_data.Date, date_format)
    CAC_data = CAC_data[
    (CAC_data.Date_Parsed .>= Date(2015, 1, 1)) .& (CAC_data.Date_Parsed .<= Date(2025, 1, 3)), 
    :]
    return CAC_data
end

function SNP_data_loading()
    SNP_data = load_data(datadir("exp_raw", "ES.txt"))

    SNP_data.Time_String = string.(SNP_data.Time)
    SNP_data.Time_adj = [
    (parse(Int, t[1:2]) * 60) + 
    (parse(Int, t[4:5]) ) 
    for t in SNP_data.Time_String ]

    SNP_data = SNP_data[
    (SNP_data.Time_adj .>= 570) .& (SNP_data.Time_adj .<= 960),
    :]

    SNP_data = calculate_RV(calculate_returns(SNP_data))

    date_format = dateformat"m/d/y"
    SNP_data.Date_Parsed = Dates.Date.(SNP_data.Date, date_format)
    SNP_data = SNP_data[
    (SNP_data.Date_Parsed .>= Date(2015, 1, 1)) .& (SNP_data.Date_Parsed .<= Date(2025, 1, 3)), 
    :]
    return SNP_data
end


println("separate_data_loading.jl loaded successfully.")