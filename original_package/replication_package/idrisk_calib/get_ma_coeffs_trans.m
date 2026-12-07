function [ma_p_coeffs_1yr,ma_p_coeffs_3yr,ma_p_coeffs_5yr] = get_ma_coeffs_trans(phi_ma,ma_length)

% starting with baseline moving average patterns
ma_p_coeffs_1yr = [1/4,1/2,3/4,1,3/4,1/2,1/4,zeros(1,ma_length)]'; 
ma_p_coeffs_3yr = [1/4,1/2,3/4,ones(1,9),3/4,1/2,1/4,zeros(1,ma_length)]';  
ma_p_coeffs_5yr = [1/4,1/2,3/4,ones(1,17),3/4,1/2,1/4,zeros(1,ma_length)]';  

% calculate additional terms from transitory risk
ma_phi_multiples_1yr = ma_p_coeffs_1yr*0;
ma_phi_multiples_3yr = ma_p_coeffs_3yr*0;
ma_phi_multiples_5yr = ma_p_coeffs_5yr*0;
for j = 1:ma_length
    ma_phi_multiples_1yr(j:j+3) = ma_phi_multiples_1yr(j:j+3) + 1/4;
    ma_phi_multiples_3yr(j:j+3) = ma_phi_multiples_3yr(j:j+3) + 1/4;
    ma_phi_multiples_5yr(j:j+3) = ma_phi_multiples_5yr(j:j+3) +1/4;
    
    ma_phi_multiples_1yr(j+4:j+7) = ma_phi_multiples_1yr(j+4:j+7) - 1/4;
    ma_phi_multiples_3yr(j+12:j+15) = ma_phi_multiples_3yr(j+12:j+15) - 1/4;
    ma_phi_multiples_5yr(j+20:j+23) = ma_phi_multiples_5yr(j+20:j+23) - 1/4;
end   

ma_p_coeffs_1yr = ma_p_coeffs_1yr + phi_ma*ma_phi_multiples_1yr;
ma_p_coeffs_3yr = ma_p_coeffs_3yr + phi_ma*ma_phi_multiples_3yr;
ma_p_coeffs_5yr = ma_p_coeffs_5yr + phi_ma*ma_phi_multiples_5yr;

