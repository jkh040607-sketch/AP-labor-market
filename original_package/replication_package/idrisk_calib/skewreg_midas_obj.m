function [resid_vec,jacobF_vec,Z_1,Z_5,ma_total_coeffs_1yr,ma_total_coeffs_5yr] ...
       =  skewreg_midas_obj(params,ma_length,Y,XX_1,XX_5)
% function wrapper for specification with temporary shocks that are
% perfectly correlated with permanent shocks and last MA_LENGH quarters;
% designed to work with lsqnonlin function in MATLAB

% starting with baseline moving average patterns
ma_p_coeffs_1yr = [1/4,1/2,3/4,1,3/4,1/2,1/4,zeros(1,ma_length)]'; 
ma_p_coeffs_5yr = [1/4,1/2,3/4,ones(1,17),3/4,1/2,1/4,zeros(1,ma_length)]';  

% parse parameters
Beta = params(1:end-1)';
Phi = params(end);


ma_phi_multiples_1yr = ma_p_coeffs_1yr*0;
ma_phi_multiples_5yr = ma_p_coeffs_5yr*0;
for j = 1:ma_length
    ma_phi_multiples_1yr(j:j+3) = ma_phi_multiples_1yr(j:j+3) + 1/4;
    ma_phi_multiples_5yr(j:j+3) = ma_phi_multiples_5yr(j:j+3) +1/4;
    
    ma_phi_multiples_1yr(j+4:j+7) = ma_phi_multiples_1yr(j+4:j+7) - 1/4;
    ma_phi_multiples_5yr(j+20:j+23) = ma_phi_multiples_5yr(j+20:j+23) - 1/4;
end    

% populate Z matrices
ma_total_coeffs_1yr = ma_p_coeffs_1yr + Phi*ma_phi_multiples_1yr;
ma_total_coeffs_5yr = ma_p_coeffs_5yr + Phi*ma_phi_multiples_5yr;

Z_1 = zeros(size(XX_1,1),size(XX_1,3));
Z_5 = Z_1;

DZ_1_DPhi = Z_1;
DZ_5_DPhi = Z_5;

for j = 1:size(XX_1,3)
    Z_1(:,j) = XX_1(:,:,j)*(ma_total_coeffs_1yr.^3);
    Z_5(:,j) = XX_5(:,:,j)*(ma_total_coeffs_5yr.^3);
    
    DZ_1_DPhi(:,j) = XX_1(:,:,j)*(3*(ma_total_coeffs_1yr.^2).*ma_phi_multiples_1yr);
    DZ_5_DPhi(:,j) = XX_5(:,:,j)*(3*(ma_total_coeffs_5yr.^2).*ma_phi_multiples_5yr);
end    

% calculate residual vector
resid_vec = [-Y(:,1) + Beta(1) + Z_1*Beta(3:end); ...
             -Y(:,2) + Beta(2) + Z_5*Beta(3:end)];
resid_vec(end-3:end) = 0;         
     
% calculate jacobian vector     
jacobF_vec = zeros(size(XX_1,1)*2,length(params));
jacobF_vec(1:size(XX_1,1),1) = 1;
jacobF_vec(1:size(XX_1,1),3:end) = [Z_1,DZ_1_DPhi*Beta(3:end)];
jacobF_vec(size(XX_1,1)+1:end-4,2) = 1;
jacobF_vec(size(XX_1,1)+1:end,3:end) = [Z_5,DZ_5_DPhi*Beta(3:end)];
