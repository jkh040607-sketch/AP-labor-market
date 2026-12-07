
%clear all;
%clc;


%cd('..');
dpath = './Data/';
rpath = './Results/';
ipath = './Intermediates/';

set(0,'DefaultAxesColorOrder',[0.0,0.0,0.5; 0.6,0.6,0.6],'DefaultAxesLineStyleOrder','-|:|--|-.');

importfile([ipath,'combo_graph_data.csv']);


recession_dates = [(1926+10/12) (1927+11/12); ...
                   (1929+8/12)  (1933+3/12); ... 
                   (1937+5/12)  (1938+6/12); ... 
                   (1945+2/12)  (1945+10/12); ... 
                   (1948+11/12) (1949+10/12); ... 
                   (1953+7/12)  (1954+5/12); ... 
                   (1957+8/12)  (1958+4/12); ... 
                   (1960+4/12)  (1961+2/12); ... 
                   (1969+12/12) (1970+11/12); ... 
                   (1973+11/12) (1975+3/12); ... 
                   (1980+1/12)  (1980+7/12); ... 
                   (1981+7/12)  (1982+11/12);...
                   (1990+7/12)  (1991+3/12);...
                   (2001+3/12)  (2001+11/12);...
                   (2007+12/12) (2009+6/12)];




% create a time index (for graphs)
time_idx= year + month/12 - 1/24;

% standardizing variables
std_claims = (initial_claims_ratio - nanmean(initial_claims_ratio))/nanstd(initial_claims_ratio);
std_emp_cuts = (fut_emp_cuts - nanmean(fut_emp_cuts))/nanstd(fut_emp_cuts);
std_opred1 = (opred1 - nanmean(opred1))/nanstd(opred1);


%% Figure 5: Equal-weighted forecast combinations and employment growth

importfile([ipath,'forecast_combo_graph_data.csv']);

time_idx = yr + month/12 - 1/24;

graph_period = time_idx >= 1967;


std_dp = (gw_dy - nanmean(gw_dy(graph_period)))./nanstd(gw_dy(graph_period));
std_claims = (initial_claims_ratio - nanmean(initial_claims_ratio(graph_period)))./nanstd(initial_claims_ratio(graph_period));

std_yhat_ew_v2 = (yhat_ew_v2 - nanmean(yhat_ew_v2(graph_period)))./nanstd(yhat_ew_v2(graph_period));
std_yhat_ew_v3 = (yhat_ew_v3 - nanmean(yhat_ew_v3(graph_period)))./nanstd(yhat_ew_v3(graph_period));


figure5 = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 5.25]);

subplot1 = subplot(1,1,1,'Parent',figure5,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');


plot1_4 = plot(repmat(time_idx,1,3),[std_claims,std_dp,std_yhat_ew_v2]);


set(plot1_4(1),'DisplayName','Initial claims','Marker','s','MarkerSize',5,'Color','red');
set(plot1_4(2),'DisplayName','Div-Price Ratio','LineWidth',1.5,'LineStyle','-');
set(plot1_4(3),'DisplayName','Equity premium combination forecast: 1928-2012','LineWidth',1.5,'LineStyle','-');
xlabel('Year','FontName','Palatino','FontSize',10);
ylabel('Standard deviations relative to mean','FontName','Palatino','FontSize',10);

axis([1965,2012,-3,5]);

shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1] );

set(gca,'FontName','Palatino');

legend([plot1_4(1),plot1_4(2),plot1_4(3)],'Location','NorthWest','orientation','horizontal');

printpdf(gcf, [rpath,'figure5']);





%% Figure A1: Here, we make another graph with cross-sectional annualized quantiles over time

data = readtable([dpath, 'Guvenen_Ozkan_Song_data.xlsx'], 'Sheet', 'GOS_data_small');
varNames = data.Properties.VariableNames;
for k = 1:numel(varNames)
    assignin('caller', varNames{k}, data.(varNames{k}));
end

figureA1 = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 7.25]);


subplot1 = subplot(2,1,1,'Parent',figureA1,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');

plot1_4a = plot([year_gos+5,year_gos+3,year_gos+1],[s_5010_5yr,s_5010_3yr,s_5010_1yr]);

set(plot1_4a(1),'DisplayName','5 year','LineWidth',2,'Marker','*');
set(plot1_4a(2),'DisplayName','3 year','LineWidth',2,'Marker','s');
set(plot1_4a(3),'DisplayName','1 year','LineWidth',2,'Marker','^');
 title(['Panel A: Difference between 50th and 10th percentiles of trailing k year real income growth rate'],...
            'FontSize',10,...
            'FontName','Palatino');
xlabel('Year','FontName','Palatino','FontSize',10);
ylabel('Difference between quantiles','FontName','Palatino','FontSize',10);
axis([1979,2011,0.3,1]);
shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1] );
set(gca,'FontName','Palatino');

subplot2 = subplot(2,1,2,'Parent',figureA1,'YGrid','on',...
    'FontName','Palatino');
box(subplot2,'on');
hold(subplot2,'on');


plot1_4b = plot([year_gos+5,year_gos+3,year_gos+1],[s_9050_5yr,s_9050_3yr,s_9050_1yr]);

set(plot1_4b(1),'DisplayName','5 year','LineWidth',2,'Marker','*');
set(plot1_4b(2),'DisplayName','3 year','LineWidth',2,'Marker','s');
set(plot1_4b(3),'DisplayName','1 year','LineWidth',2,'Marker','^');
 title(['Panel B: Difference between 90th and 50th percentiles of trailing k year real income growth rate'],...
            'FontSize',10,...
            'FontName','Palatino');
xlabel('Year','FontName','Palatino','FontSize',10);
ylabel('Difference between quantiles','FontName','Palatino','FontSize',10);
axis([1979,2011,0.3,1]);
shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1] );
set(gca,'FontName','Palatino');
legend([plot1_4b(1),plot1_4b(2),plot1_4b(3)],'Location','NorthWest');

printpdf(gcf, [rpath,'figureA1']);



%% figure 2: employment growth volatility plot


importfile([ipath,'estimated_linindices_all.csv']);

timeidx = yy + qq/4 - 1/8;


std_claims = (initial_claims_ratio - nanmean(initial_claims_ratio))./nanstd(initial_claims_ratio);
std_vol1 = (resid_emp_vol_no_wgt - nanmean(resid_emp_vol_no_wgt(~isnan(initial_claims_ratio))))./...
            nanstd(resid_emp_vol_no_wgt(~isnan(initial_claims_ratio)));
std_vol2 = (combo_ind_2 - nanmean(combo_ind_2(~isnan(initial_claims_ratio))))./...
            nanstd(combo_ind_2(~isnan(initial_claims_ratio)));


figure2 = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 5.25]);

subplot1 = subplot(1,1,1,'Parent',figure2,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');


plot1_4 = plot(repmat(timeidx,1,3),[std_claims,std_vol2,std_vol1]);


set(plot1_4(1),'DisplayName','Initial claims','LineWidth',2);
set(plot1_4(2),'DisplayName','Skewness Index','LineWidth',2);
set(plot1_4(3),'DisplayName','Employment growth volatility','Marker','s','MarkerSize',6);
xlabel('Year','FontName','Palatino','FontSize',10);
ylabel('Standard deviations relative to mean','FontName','Palatino','FontSize',10);

axis([1965,2012,-4,4]);

shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1] );

set(gca,'FontName','Palatino');

legend([plot1_4(1),plot1_4(2),plot1_4(3)],'Location','NorthEast');

printpdf(gcf, [rpath,'figure2']);



