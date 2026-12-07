function [figureA2, figureA3] = summary_plots( ...
    log_wc, ...
    log_r, ...
    log_rf, ...
    level_r, ...
    level_rf, ...
    resid_wc, ...
    resid_r, ...
    grid_options)

rpath = './Results/';


% TODO add documentation
global OUTPUT_DIR
global FROM_QUARTERLY_TO_ANNUAL_PERCENT;

set(0,'DefaultAxesColorOrder',[0.0,0.0,0.5; 0.6,0.6,0.6],'DefaultAxesLineStyleOrder','-|:|--|-.');

% Note: all summary plot values are in level terms

LINE_WIDTH = 0.8;

% Helper function for legend formatting for sigma
format_legend_fun_sig = @(x)(['\sigma = ', num2str(sqrt(grid_options.sigma2_grid(x)))]);
format_legend_fun_x = @(x)(['x = ', num2str(grid_options.x_grid(31*x))]);

% line formats
line_styles = {'-', '--', ':'};

%% =======================================
%%       first figure
%% =======================================
figureA2 = tiledlayout(2,2, 'TileSpacing', 'compact');
set(gcf, 'Color', 'w');

%% Plot the PD and WC ratios for the market return against x_t for different levels of
%% sigma^2_t and export figure

wc_EE_error = max(abs(resid_wc));
pd_EE_error = max(abs(resid_r));

pd_r_reshape = reshape( ...
    exp(log_r), ...
    grid_options.num_grid_points, ...
    grid_options.num_grid_points);

wc_reshape = reshape( ...
    log_wc, ...
    grid_options.num_grid_points, ...
    grid_options.num_grid_points);


nexttile(1);
hold on;
wc_step = 6;
wc_steps = 5:wc_step:grid_options.num_grid_points;
num_lines = length(wc_steps);
for i = 1:num_lines
    plot(linspace( ...
            grid_options.x_grid_min, ...
            grid_options.x_grid_max, ...
            grid_options.num_grid_points)', ...
         wc_reshape(wc_steps(i),:)', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ax = gca;
ax.FontName = 'Palatino';
xlabel('skewness (x_t)','FontName','Palatino','FontSize',10)
ylabel('log WC ratio','FontName','Palatino','FontSize',10)
title('log WC ratio','FontName','Palatino','FontSize',10)

str = sprintf('max EE error = %.3e', wc_EE_error);
text('Units', 'normalized', ... 
     'Position', [0.02, 0.95], ... 
     'String', str, ...
     'FontSize', 10, ...
     'FontWeight', 'bold', ...
     'FontName', 'Palatino');


nexttile(2);
hold on;
pd_r_step = 6;
pd_r_steps = 5:pd_r_step:grid_options.num_grid_points;
num_lines = length(pd_r_steps);
for i = 1:num_lines
    plot(linspace( ...
            grid_options.x_grid_min, ...
            grid_options.x_grid_max, ...
            grid_options.num_grid_points)', ...
         log(pd_r_reshape(pd_r_steps(i), :))', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ax = gca;
ax.FontName = 'Palatino';
xlabel('skewness (x_t)','FontName','Palatino','FontSize',10);
ylabel('Log Price-Dividend Ratio','FontName','Palatino','FontSize',10);
title('Log Price-Dividend Ratio','FontName','Palatino','FontSize',10);

str = sprintf('max EE error = %.3e', pd_EE_error);
text('Units', 'normalized', ... 
     'Position', [0.02, 0.95], ... 
     'String', str, ...
     'FontSize', 10, ...
     'FontWeight', 'bold', ...
     'FontName', 'Palatino');


lgd1 = legend(figureA2.Children(4:3), arrayfun( ...
         format_legend_fun_sig, ... 
         wc_steps, ...
         'UniformOutput', false), ...
         'Location', 'southoutside', 'Orientation', 'horizontal');
lgd1.Layout.Tile = 'north';  % Places it just under top row


nexttile(3);
hold on;
for i = 1:num_lines
    plot(linspace( ...
            grid_options.sigma_grid_min, ...
            grid_options.sigma_grid_max, ...
            grid_options.num_grid_points)', ...
         wc_reshape(:, wc_steps(i))', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ax = gca;
ax.FontName = 'Palatino';
xlabel('variance (\sigma_t)','FontName','Palatino','FontSize',10)
ylabel('log WC ratio','FontName','Palatino','FontSize',10)
title('log WC ratio','FontName','Palatino','FontSize',10)


nexttile(4);
hold on;
pd_r_step = 6;
pd_r_steps = 5:pd_r_step:grid_options.num_grid_points;
num_lines = length(pd_r_steps);
for i = 1:num_lines
    plot(linspace( ...
            grid_options.sigma_grid_min, ...
            grid_options.sigma_grid_max, ...
            grid_options.num_grid_points)', ...
         log(pd_r_reshape(:, pd_r_steps(i)))', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ax = gca;
ax.FontName = 'Palatino';
xlabel('variance ( \sigma^2_t)','FontName','Palatino','FontSize',10);
ylabel('Log Price-Dividend Ratio','FontName','Palatino','FontSize',10);
title('Log Price-Dividend Ratio','FontName','Palatino','FontSize',10);



lgd2 = legend(figureA2.Children(2:1), arrayfun( ...
         format_legend_fun_x, ... 
         wc_steps, ...
         'UniformOutput', false), ...
              'Location', 'southoutside', 'Orientation', 'horizontal');
lgd2.Layout.Tile = 'south';  % Places it just under bottom row

if grid_options.simulation_case == 1 && grid_options.representative_agent == 0
    printpdf(gcf, [rpath,'figureA2']);
end



%% =======================================
%%       second figure
%% =======================================
figureA3 = tiledlayout(2,3, 'TileSpacing', 'compact');

set(gcf, 'Color', 'w');

%% Plot the equity-premium against x_t for different levels of sigma^2_t 
%% and export figure
equity_premium_wc = level_r - level_rf;
ep_wc_reshape = reshape( ...
    FROM_QUARTERLY_TO_ANNUAL_PERCENT * equity_premium_wc, ...
    grid_options.num_grid_points, ...
    grid_options.num_grid_points);

%subplot(2,3,1, 'FontName','Palatino');
nexttile(1);
hold on;
ep_step = 6;
ep_sigma_steps = 5:ep_step:grid_options.num_grid_points;
num_lines = length(ep_sigma_steps);
for i = 1:num_lines
    plot(linspace( ...
            grid_options.x_grid_min, ...
            grid_options.x_grid_max, ...
            grid_options.num_grid_points)', ...
         ep_wc_reshape(ep_sigma_steps(i),:)', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH); 
end
hold off;
ylim([0,20])
xlim([grid_options.x_grid_min, grid_options.x_grid_max])
ax = gca;
ax.FontName = 'Palatino';
xlabel('skewness (x_t)','FontName','Palatino','FontSize',10);
ylabel('Equity premium','FontName','Palatino','FontSize',10);
title('Equity premium','FontName','Palatino','FontSize',10);

%subplot(2,3,4, 'FontName','Palatino');
nexttile(4);
hold on;
temp_ep_wc_reshape = ep_wc_reshape;
temp_ep_wc_reshape(1,:) = [];
ep_step = 6;
ep_x_steps = 5:ep_step:grid_options.num_grid_points;
num_lines = length(ep_x_steps);
for i = 1:num_lines
    plot(linspace( ...
            0.1, ...
            grid_options.sigma_grid_max, ...
            grid_options.num_grid_points-1)', ...
         temp_ep_wc_reshape(:,ep_x_steps(i))', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ylim([0,20])
xlim([0, grid_options.sigma_grid_max])
ax = gca;
ax.FontName = 'Palatino';
xlabel('variance (\sigma^2_t)','FontName','Palatino','FontSize',10);
ylabel('Equity premium','FontName','Palatino','FontSize',10);
title('Equity premium','FontName','Palatino','FontSize',10);

%% Plot the standard deviation of market return minus risk free return
%% against x_t for different levels of sigma^2_t and export figure

% Calculate variance of market return minus risk free return
var_R_minus_RF_wc = zeros(grid_options.num_collocation_points, 1);
for k=1:grid_options.num_collocation_points
    pd_wc_r = grid_options.cheb_terms_curr(k,:) ...
              * grid_options.coeffs_pd_wc_r';
    pd_prime_wc_r = grid_options.quad_cheb_terms(:,:,k) ...
                    * grid_options.coeffs_pd_wc_r';

    pd_wc_rf = grid_options.cheb_terms_curr(k,:) * grid_options.coeffs_pd_wc_rf';

    R_minus_RF = exp(log(exp(pd_prime_wc_r) + 1) - pd_wc_r + ...
                     grid_options.aggdgth_grid(:, k)) ...
                 - exp(-pd_wc_rf);
    var_R_minus_RF_wc(k) = grid_options.quad_weights'*(R_minus_RF.^2) ...
                           - equity_premium_wc(k).^2;
end
std_R_minus_RF_wc = sqrt(abs(var_R_minus_RF_wc));
std_R_minus_RF_wc_reshape = reshape( ...
    200 * std_R_minus_RF_wc, ... % TODO replace 200 with constant
    grid_options.num_grid_points, ...
    grid_options.num_grid_points);

%subplot(2,3,2, 'FontName','Palatino');
nexttile(2);
hold on;
std_R_minus_RF_step = 6;
std_R_minus_RF_sigma_steps = 5:std_R_minus_RF_step:grid_options.num_grid_points;
num_lines = length(std_R_minus_RF_sigma_steps);
for i = 1:num_lines
    plot(linspace( ...
            grid_options.x_grid_min, ...
            grid_options.x_grid_max, ...
            grid_options.num_grid_points)', ...
         std_R_minus_RF_wc_reshape(std_R_minus_RF_sigma_steps(i),:)', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ylim([10,40])
xlim([grid_options.x_grid_min, grid_options.x_grid_max])
ax = gca;
ax.FontName = 'Palatino';
xlabel('skewness (x_t)','FontName','Palatino','FontSize',10);
ylabel('Std. dev. of R_m - R_f','FontName','Palatino','FontSize',10);
title('Std. dev. of R_m - R_f','FontName','Palatino','FontSize',10);

%subplot(2,3,5, 'FontName','Palatino');
nexttile(5);
hold on;
temp_std_R_minus_RF_wc_reshape = std_R_minus_RF_wc_reshape;
temp_std_R_minus_RF_wc_reshape(1,:) = [];
std_R_minus_RF_step = 6;
std_R_minus_RF_sigma_steps = 5:std_R_minus_RF_step:grid_options.num_grid_points;
num_lines = length(std_R_minus_RF_sigma_steps);
for i = 1:num_lines
    plot(sqrt(linspace( ...
            0.1, ...
            grid_options.sigma_grid_max, ...
            grid_options.num_grid_points-1))', ...
         temp_std_R_minus_RF_wc_reshape(:,std_R_minus_RF_sigma_steps(i))', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ylim([5,45])
xlim([0, grid_options.sigma_grid_max-1])
ax = gca;
ax.FontName = 'Palatino';
xlabel('volatility (\sigma_t)','FontName','Palatino','FontSize',10);
ylabel('Std. dev. of R_m - R_f','FontName','Palatino','FontSize',10);
title('Std. dev. of R_m - R_f','FontName','Palatino','FontSize',10);

%% Plot the Sharpe ratio of the market portfolio against x_t for different
%% levels of sigma^2_t and export figure
sharpe_market_wc_reshape = reshape( ...
    2*equity_premium_wc ./ std_R_minus_RF_wc, ... % Replace 2 with labeled constant
    grid_options.num_grid_points, ...
    grid_options.num_grid_points);

%subplot(2,3,3, 'FontName','Palatino');
nexttile(3);
hold on;
sharpe_market_step = 6;
sharpe_market_sigma_steps = 5:sharpe_market_step:grid_options.num_grid_points;
num_lines = length(sharpe_market_sigma_steps);
for i = 1:num_lines
    plot(linspace( ...
            grid_options.x_grid_min, ...
            grid_options.x_grid_max, ...
            grid_options.num_grid_points)', ...
         sharpe_market_wc_reshape(sharpe_market_sigma_steps(i),:)', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ylim([0.15,0.5])
xlim([grid_options.x_grid_min, grid_options.x_grid_max])
ax = gca;
ax.FontName = 'Palatino';
xlabel('skewness (x_t)','FontName','Palatino','FontSize',10);
ylabel('Sharpe ratio of R_m','FontName','Palatino','FontSize',10);
title('Sharpe ratio of R_m','FontName','Palatino','FontSize',10);

lgd1 = legend(figureA3.Children(6:4), arrayfun( ...
         format_legend_fun_sig, ... 
         sharpe_market_sigma_steps, ...
         'UniformOutput', false), ...
              'Location', 'southoutside', 'Orientation', 'horizontal');
lgd1.Layout.Tile = 'north';  % Places it just under bottom row

%subplot(2,3,6, 'FontName','Palatino');
nexttile(6);
hold on;
temp_sharpe_market_wc_reshape = sharpe_market_wc_reshape;
temp_sharpe_market_wc_reshape(1,:) = [];
sharpe_market_step = 6;
sharpe_market_x_steps = 5:sharpe_market_step:grid_options.num_grid_points;
num_lines = length(sharpe_market_x_steps);
for i = 1:num_lines
    plot(sqrt(linspace( ...
            0.1, ...
            grid_options.sigma_grid_max, ...
            grid_options.num_grid_points-1))', ...
         temp_sharpe_market_wc_reshape(:,sharpe_market_x_steps(i))', ...
         'LineStyle', line_styles{mod(i-1, length(line_styles)) + 1}, ...
         'LineWidth', LINE_WIDTH);
end
hold off;
ylim([0.05,0.5])
xlim([0, grid_options.sigma_grid_max-1])
ax = gca;
ax.FontName = 'Palatino';
xlabel('volatility (\sigma_t)','FontName','Palatino','FontSize',10);
ylabel('Sharpe ratio of R_m','FontName','Palatino','FontSize',10);
title('Sharpe ratio of R_m','FontName','Palatino','FontSize',10);


% ax1 = subplot(2,3,1); % Reference subplot 1 for top row
% legend(arrayfun( ...
%         format_legend_fun_sig, ... 
%         sharpe_market_sigma_steps, ...
%         'UniformOutput', false), ...
%        'Orientation', 'Horizontal',...
%        'Location', 'best');
% legend('boxoff');
% legend_position_top = [0.35 0.5 0.3 0.05]; % Manually position the legend
% legend(ax1, 'Position', legend_position_top);
% 
% 
% 
% % Bottom Row Legend
% ax4 = subplot(2,3,4); % Reference subplot 4 for bottom row
% legend(arrayfun( ...
%         format_legend_fun_x, ... 
%         sharpe_market_x_steps, ...
%         'UniformOutput', false), ...
%        'Orientation', 'horizontal');
% legend('boxoff'); 
% legend_position_bottom = [0.35 0.02 0.3 0.05];
% legend(ax4, 'Position', legend_position_bottom);


lgd2 = legend(figureA3.Children(3:1), arrayfun( ...
         format_legend_fun_x, ... 
         sharpe_market_x_steps, ...
         'UniformOutput', false), ...
              'Location', 'southoutside', 'Orientation', 'horizontal');
lgd2.Layout.Tile = 'south';  % Places it just under bottom row



if grid_options.simulation_case == 1 && grid_options.representative_agent == 0
    printpdf(gcf, [rpath,'figureA3']);
end
