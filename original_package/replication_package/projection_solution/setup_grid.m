function [output] = setup_grid(grid_options)
% Parses parameters and generates initial fundamentals grid for numerical 
% solution for returns and consumption in a model with Epstein-Zin preferences
% and incomplete market shocks of the form considered in Schmidt (2016).

default_options = struct();

default_options.delta = 0.9745; % Rate of time preference

default_options.gamma = 11; % Risk aversion

default_options.psi = 2; % Elasticity of Intertemporal Substitution

default_options.mu_c = 0.02 / 4; % Drift of consumption growth
default_options.mu_d = 0.0075 / 4; % Drift of dividend growth

default_options.phi_c = 0.000366; % Loading of expected consumption growth on x
default_options.phi_d = 0.025; % Loading of expected dividend growth on x

default_options.rho_x = 0.8847; % Persistence of x process
default_options.rho_sigma = 0.9446; % Persistence of sigma^2 process

default_options.mu_b_bar = -0.18; % Average consumption decline given disaster
default_options.mu_b_slope_x = 0; % Sensitivity of avg disaster size to x
default_options.mu_b_slope_cgth = 0; % Sensitivity of avg disaster size to consumption growth

default_options.sigma_b_bar = 0.115; % Standard deviation of disaster magnitude
default_options.sigma_b_slope_x = 0; % Sensitivity of bad shock vol to x
default_options.sigma_b_slope_cgth = 0; % Sensitivity of bad shock vol to consumption growth

default_options.lambda_0 = 0.0065; % Average idiosyncratic jump intensity
default_options.lambda_1 = -0.0026; % Sensitivity of quarterly jump intensity to
                                    % a one standard deviation change in x
default_options.lambda_slope_cgth = 0; % TODO add description

default_options.varphi_c = 0.0125; % Standard deviation of shock to consumption growth
default_options.varphi_d =  0.045; % Standard deviation of shock to dividend growth
default_options.varphi_x = sqrt(1 - default_options.rho_x^2); % Standard deviation of shock to x
default_options.varphi_sigma = 0.1674; % Standard deviation of shock to sigma^2

default_options.pi_c = 2.5; % Loading of dividend innovation on consumption growth innovation
default_options.pi_x = 0.04; % Loading of dividend innovation on x innovation
default_options.pi_sigma = -0.0896; % Loading of dividend innovation on sigma^2 innovation

default_options.chi = -0.66; % Correlation of shocks to x and sigma^2

default_options.x_grid_min = -4; % Lower bound of x for projection solution grid
default_options.x_grid_max = 4; % Upper bound of x for projection solution grid
default_options.sigma_grid_min = 0; % Lower bound of sigma for projection solution grid
default_options.sigma_grid_max = 3; % Upper bound of sigma for projection solution grid
default_options.approx_pol_degree = 4; % Polynomial approximation degree
default_options.num_grid_points = 31; % Number of points along one dimension of 
                                      % projection solution grids

default_options.diag_mode = false; % If true, solve the model using both the VC and WC
                                   % methods and produces diagnostic plots. If false, 
                                   % solve the model using only the VC method and do not
                                   % generate diagnostic plots

default_options.simulation_case = 1;

default_fields = fieldnames(default_options);

input_fields = fieldnames(grid_options);

if ~all(ismember(default_fields, input_fields))
    missing_fields = setdiff(default_fields, input_fields);
    for i = 1:numel(missing_fields)
        sprintf( ...
            'Input to SETUP_GRID is missing ''%s'',\nreplacing with default value of %G.', ...
            missing_fields{i}, ...
            default_options.(missing_fields{i}))
            grid_options.(missing_fields{i}) = default_options.(missing_fields{i});
    end
end

% Set up x and sigma^2 grids
[x_grid, sigma2_grid] = meshgrid( ...
    linspace( ...
        grid_options.x_grid_min, ...
        grid_options.x_grid_max, ...
        grid_options.num_grid_points)',...
    linspace( ...
        grid_options.sigma_grid_min, ...
        grid_options.sigma_grid_max, ...
        grid_options.num_grid_points)');
x_grid = vec(x_grid);
sigma2_grid = vec(sigma2_grid);
num_collocation_points = length(x_grid);

% Compute Gauss-Hermite quadrature nodes and weights
int_accuracy = 5;
[quad_grid_orth, quad_weights] = nwspgr('GQN', 4, int_accuracy);
num_quad_nodes = size(quad_weights, 1);

% Set up grids for future states at each quadrature node
xprime_grid  = zeros(num_quad_nodes, num_collocation_points);
sigma2prime_grid = zeros(num_quad_nodes, num_collocation_points);
aggcgth_grid = zeros(num_quad_nodes, num_collocation_points);
aggdgth_grid = zeros(num_quad_nodes, num_collocation_points);
shocks = zeros(num_quad_nodes, 4, num_collocation_points);
shocks_ = zeros(num_quad_nodes, 4, num_collocation_points);


if grid_options.simulation_case == 3 || grid_options.simulation_case == 4
VCV = [ ...
    grid_options.varphi_c^2, ...
    0, ...
    0 , ...
    0; ... % row end
    0, ...
    (grid_options.pi_x^2 * grid_options.varphi_x^2) ...
        + (grid_options.pi_sigma^2 * grid_options.varphi_sigma^2), ...
    grid_options.pi_x * grid_options.varphi_x^2 , ...
    grid_options.pi_sigma * grid_options.varphi_sigma^2; ... % row end
    0, ...
    grid_options.pi_x * grid_options.varphi_x^2, ...
    grid_options.varphi_x^2, ...
    grid_options.chi * grid_options.varphi_x * grid_options.varphi_sigma; ... % row end
    0, ...
    grid_options.pi_sigma * grid_options.varphi_sigma^2, ...
    grid_options.chi * grid_options.varphi_x * grid_options.varphi_sigma, ...
    grid_options.varphi_sigma^2 ];
else
VCV = [ ...
    grid_options.varphi_c^2, ...
    grid_options.pi_c * grid_options.varphi_c^2, ...
    0 , ...
    0; ... % row end
    grid_options.pi_c * grid_options.varphi_c^2, ...
    (grid_options.pi_c^2 * grid_options.varphi_c^2) ...
        + grid_options.varphi_d^2 ...
        + (grid_options.pi_x^2 * grid_options.varphi_x^2) ...
        + (grid_options.pi_sigma^2 * grid_options.varphi_sigma^2), ...
    grid_options.pi_x * grid_options.varphi_x^2 , ...
    grid_options.pi_sigma * grid_options.varphi_sigma^2; ... % row end
    0, ...
    grid_options.pi_x * grid_options.varphi_x^2, ...
    grid_options.varphi_x^2, ...
    grid_options.chi * grid_options.varphi_x * grid_options.varphi_sigma; ... % row end
    0, ...
    grid_options.pi_sigma * grid_options.varphi_sigma^2, ...
    grid_options.chi * grid_options.varphi_x * grid_options.varphi_sigma, ...
    grid_options.varphi_sigma^2 ];
end

for j = 1:num_collocation_points
    % Calculate grid for future shocks
    pre_mult = chol(VCV)';
    shocks(:,:,j) = transpose(pre_mult * quad_grid_orth');
    if grid_options.simulation_case == 1 || grid_options.simulation_case == 2
        aggcgth_grid(:,j) = grid_options.mu_c + (grid_options.phi_c * x_grid(j)) + ...
                            (sqrt(sigma2_grid(j)) * shocks(:,1,j));
        aggdgth_grid(:,j) = grid_options.mu_d + (grid_options.phi_d * x_grid(j)) + ...
                            (sqrt(sigma2_grid(j)) * shocks(:,2,j));
    else
        pre_mult_ = chol([grid_options.varphi_c^2, grid_options.pi_c*grid_options.varphi_c^2,0,0; ...
                     grid_options.pi_c*grid_options.varphi_c^2, ...
                     default_options.pi_c^2*default_options.varphi_c^2 + default_options.varphi_d^2,0,0; ...
                     0,0,1,0;0,0,0,1])'; % homoskedastic component
        shocks_(:,:,j) = transpose(pre_mult_ * quad_grid_orth');
        aggcgth_grid(:,j) = grid_options.mu_c + (grid_options.phi_c * x_grid(j)) + ...
                            shocks_(:,1,j); % homoskedastic
        aggdgth_grid(:,j) = grid_options.mu_d + (grid_options.phi_d * x_grid(j)) + ...
                            (sqrt(sigma2_grid(j)) * shocks(:,2,j)) + shocks_(:,2,j); % partially homoskedastic (the varphic and varphid
                                                                                     % portions are homoskedastic so untouched by sigma_t)
    end
    xprime_grid(:,j) = (grid_options.rho_x * x_grid(j)) + ...
                       (sqrt(sigma2_grid(j)) * shocks(:,3,j));    
    sigma2prime_grid(:,j) = 1 - grid_options.rho_sigma + (grid_options.rho_sigma * sigma2_grid(j)) + ...
                            (sqrt(sigma2_grid(j)) * shocks(:,4,j));

end

% Calculate the certainty equivalent that directly enters the recursions

% Produce the mean and volatility of the disaster shocks
mu_b_grid = grid_options.mu_b_bar ...
            + (grid_options.mu_b_slope_x * xprime_grid) ...
            + (grid_options.mu_b_slope_cgth * (aggcgth_grid - grid_options.mu_c));
sigma_b_grid = grid_options.sigma_b_bar ...
               + (grid_options.sigma_b_slope_x * xprime_grid) ...
               + (grid_options.sigma_b_slope_cgth * (aggcgth_grid - grid_options.mu_c));
lambda_t_grid = grid_options.lambda_0 + (grid_options.lambda_1 * xprime_grid) ...
                + (grid_options.lambda_slope_cgth * (aggcgth_grid - grid_options.mu_c));
if grid_options.nonnegative_lambda == true
    lambda_t_grid = smooth_nonnegative(lambda_t_grid);
end

% Using grids to assign min and max values for support of state space since 
% chebyshev polynomials are defined on (-1,1)
x_min = min([xprime_grid(:);x_grid(:)])-1/2*grid_options.varphi_x;
x_max = max([xprime_grid(:);x_grid(:)])+1/2*grid_options.varphi_x;
sigma2_min = min([sigma2prime_grid(:);sigma2_grid(:)])-1/2*grid_options.varphi_sigma;
sigma2_max = max([sigma2prime_grid(:);sigma2_grid(:)])+1/2*grid_options.varphi_sigma;

% Calculate chebyshev polynomials at grid points

% Current state first
if grid_options.bspline
    cheb_terms_curr = bspline_2D( ...
        x_grid, ...
        x_min, ...
        x_max, ...
        sigma2_grid, ...
        sigma2_min, ...
        sigma2_max, ...
        grid_options.approx_pol_degree, ...
        grid_options.approx_pol_degree);
    quad_cheb_terms = zeros( ...
        num_quad_nodes, ...
        (grid_options.approx_pol_degree + 3)^2, ...
        num_collocation_points);
    for j = 1:num_collocation_points
        quad_cheb_terms(:,:,j) = bspline_2D( ...
            xprime_grid(:,j), ...
            x_min, ...
            x_max, ...
            sigma2prime_grid(:,j), ...
            sigma2_min, ...
            sigma2_max, ...
            grid_options.approx_pol_degree, ...
            grid_options.approx_pol_degree);
    end
else
    cheb_terms_curr = cheb_poly_2D( ...
        x_grid, ...
        x_min, ...
        x_max, ...
        sigma2_grid, ...
        sigma2_min, ...
        sigma2_max, ...
        grid_options.approx_pol_degree, ...
        grid_options.approx_pol_degree);
    
    
    quad_cheb_terms = zeros( ...
        num_quad_nodes, ...
        (grid_options.approx_pol_degree + 1)^2, ...
        num_collocation_points);
    
    for j = 1:num_collocation_points
        quad_cheb_terms(:,:,j) = cheb_poly_2D( ...
            xprime_grid(:,j), ...
            x_min, ...
            x_max, ...
            sigma2prime_grid(:,j), ...
            sigma2_min, ...
            sigma2_max, ...
            grid_options.approx_pol_degree, ...
            grid_options.approx_pol_degree);
    end
end

% Populate output struct
output = grid_options;

output.xprime_grid = xprime_grid;
output.sigma2prime_grid = sigma2prime_grid;
output.aggcgth_grid = aggcgth_grid;
output.aggdgth_grid = aggdgth_grid;
output.VCV = VCV;
output.shocks = shocks;

output.mu_b_grid = mu_b_grid;
output.sigma_b_grid = sigma_b_grid;
output.lambda_t_grid = lambda_t_grid;

output.x_grid = x_grid;
output.x_min = x_min;
output.x_max = x_max;
output.sigma2_grid = sigma2_grid;
output.sigma2_min = sigma2_min;
output.sigma2_max = sigma2_max;

output.num_collocation_points = num_collocation_points;

output.cheb_terms_curr = cheb_terms_curr;
output.num_quad_nodes = num_quad_nodes;
output.quad_weights = quad_weights;
output.quad_cheb_terms = quad_cheb_terms;

output.bspline = grid_options.bspline;


if output.representative_agent == 0 && output.simulation_case == 1
    table2 = {'Parameter', 'Value', 'Description'};
    table2 = [table2; {'$\lambda_0$', num2str(output.lambda_0), 'Average idiosyncratic jump intensity'}];
    table2 = [table2; {'$\lambda_1$', num2str(output.lambda_1), 'Sensitivity of quarterly jump intensity to a one'}];
    table2 = [table2; {'', '', 'standard deviation change in $x_t$'}];
    table2 = [table2; {'$\mu_b$', num2str(output.mu_b_bar), 'Average consumption decline given a disaster'}];
    table2 = [table2; {'$\sigma_b$', num2str(output.sigma_b_bar), 'Standard deviation of disaster magnitude'}];
    table2 = [table2; {'', '' , ''}];
    table2 = [table2; {'$\rho_x$', num2str(output.rho_x), 'Persistence of $x_t$ process'}];
    table2 = [table2; {'$\rho_{\sigma}$', num2str(output.rho_sigma), 'Persistence of $\sigma^2_t$ process'}];
    table2 = [table2; {'$\mu_c$', [num2str(output.mu_c*4), ' / 4'], 'Drift of consumption growth'}];
    table2 = [table2; {'$\mu_d$', [num2str(output.mu_d*4), ' / 4'], 'Drift of dividend growth'}];
    table2 = [table2; {'$\phi_c$', num2str(output.phi_c), 'Loading of expected consumption growth on $x_t$'}];
    table2 = [table2; {'$\phi_x$', num2str(output.phi_d), 'Loading of expected dividend growth on $x_t$'}]; %!!!!!!!!
    table2 = [table2; {'', '' , ''}];
    table2 = [table2; {'$\varphi_c$', num2str(output.varphi_c), 'Standard deviation of shock to $\delta c_t$'}];
    table2 = [table2; {'$\varphi_d$', num2str(output.varphi_d), 'Standard deviation of independent shock to $\delta d_t$'}];
    table2 = [table2; {'$\varphi_x$', '$\sqrt{1-\rho^2_x}$', 'Standard deviation of shock to $x_t$'}];
    table2 = [table2; {'$\varphi_{\sigma}$', num2str(output.varphi_sigma), 'Standard deviation of shock to $\sigma^2_t$'}];
    table2 = [table2; {'$\pi_c$', num2str(output.pi_c), 'Loading of dividend innovation on $\delta c_t$ innovation'}];
    table2 = [table2; {'$\pi_x$', num2str(output.pi_x), 'Loading of dividend innovation on $x_t$ innovation'}];
    table2 = [table2; {'$\pi_{\sigma}$', num2str(output.pi_sigma), 'Loading of dividend innovation on $\sigma^2_t$ innovation'}];
    table2 = [table2; {'$\chi$', num2str(output.chi), 'Correlation of shocks to $x_t$ and $\sigma^2_t$'}];
    table2 = [table2; {'', '' , ''}];
    table2 = [table2; {'$\gamma$', num2str(output.gamma), 'Relative risk aversion coefficient'}];
    table2 = [table2; {'$\delta$', num2str(output.delta), 'Rate of time preference (quarterly)'}];
    table2 = [table2; {'\psi$', num2str(output.psi), 'Intertemporal elasticity of substitution'}];

    texify('./Results/table2.tex',table2);

    output.table2 = table2;

end
