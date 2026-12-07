function p = parse_params_v3(log_params)

% all parameters are nonnegative, so we define them in logs
params = exp(log_params);


% begin by calculating sigma_n, sigma_g, and sigma_b
sigma_p = params(1);
sigma_e = params(2);

sigma_j = sigma_p*params(3); % params(1) = sigma_j / sigma_p
sigma_n = sqrt(sigma_p^2-sigma_j^2); % variance of state independent permanent shock


lambda_0b = params(4);
lambda_0g = params(4)*params(5);


mu_s_ratio = params(6);

sigma_s = sigma_j/sqrt((lambda_0g+lambda_0b)*(1+mu_s_ratio.^2));

mu_b = -mu_s_ratio*sigma_s;
mu_g =  mu_s_ratio*sigma_s;

sigma_b = sigma_s;
sigma_g = sigma_s;

% translating parameter vector into primitives for simulation;
p.mu_g = mu_g;
p.mu_b = mu_b;
p.sigma_g = sigma_g;
% function can accept a negative input argument for standard deviation,
% which indicates that the gamma random variable is multiplied by -1
% we build this into the definitions of sigma_b and sigma_n here
p.sigma_b = -sigma_b; 
p.sigma_n = sigma_n;
p.sigma_e = sigma_e;
p.nu_g = params(7);  % tail thickness for jump distributions
p.nu_b = params(7); % tail thickness for jump distributions
p.nu_n = params(8); % tail thickness for permanent diffusion distributions
p.nu_e = params(9); % tail thickness for permanent diffusion distributions
p.lambda_0g = lambda_0g;
p.lambda_0b = lambda_0b;
p.lambda_1g = lambda_0g*params(10);
p.lambda_1b = lambda_0g*params(10);
p.phi_ma = params(11);
