# 纯 Python 完整复现工程：Schmidt (2025, JFE)

> **论文**：Schmidt, L. D. W. (2025). *Climbing and falling off the ladder: Asset pricing implications of labor market event risk*. **Journal of Financial Economics**, 172, 104131.  
> **官方源包**：[`../original_package/replication_package/`](../original_package/replication_package/)（Mendeley Data DOI: `10.17632/4kwh3zzrrz.2`）

本目录将原论文中混合 **MATLAB + Stata**（在 42 核服务器上需运行约 92 分钟）的全部代码**100% 迁移为纯 Python + Numba 并行加速实现**，在本机 Mac 上全量运行（含 10,000×3 次傅里叶反演个体收入分布模拟 + 8×50,000=400,000 次异质性代理人资产定价蒙特卡洛模拟）总耗时仅需 **约 1 分钟**，且与官方提供的全部 14 张参考 `.tex` 表格达到 **逐字节完全一致（0-byte diff）**。

---

## 一、快速运行方法

在项目根目录下使用本机 Anaconda Python 一键运行并自动核验所有表格与图片：

```bash
# 全量复现（默认与原论文一致：每个模型设定 50,000 次模拟，总耗时约 55 秒）
/opt/anaconda3/bin/python python_replication/run_all.py

# 快速调试模式（将资产定价模拟次数调为 5,000 次）
/opt/anaconda3/bin/python python_replication/run_all.py --num-sims 5000

# 仅核验 Results/ 中已生成的 17 张表与 11 张图是否与官方基准一致
/opt/anaconda3/bin/python python_replication/run_all.py --verify-only
```

也可以单独运行任意子模块：

```bash
/opt/anaconda3/bin/python python_replication/part1_skewness_moments.py
/opt/anaconda3/bin/python python_replication/part2_empirical_stata.py
/opt/anaconda3/bin/python python_replication/part3a_emp_graphs_irf.py
/opt/anaconda3/bin/python python_replication/part3b_idrisk_calib.py
/opt/anaconda3/bin/python python_replication/part3c_projection_model.py
```

---

## 二、模块结构与图表映射对照表

| Python 脚本 | 对应原版 MATLAB / Stata 脚本 | 产出的正文与附录图表（位于 `Results/`） | 单步耗时 |
| :--- | :--- | :--- | :---: |
| `part1_skewness_moments.py` + `idrisk/skewness_midas.py` | `a_matlab_pt1.m`<br>`idrisk_calib/skewness_fit_and_moments.m`<br>`toolbox/estimate3PRF.m` | **Figure 1** (`figure1panelA/B/C.pdf`)<br>**Table A4** (`tableA4.tex`), **Table A5** (`tableA5.tex`)<br>中间文件：`Intermediates/skew_indices_hd2.csv`, `HD_post_v2.pkl` | ~4 秒 |
| `part2_empirical_stata.py` | `b_stata.do`<br>`stata/predictability_tables.do`<br>`stata/predictability_tables_bivariate.do`<br>`stata/volatility_tests.do` | **Table 5** (`table5.tex`，核心股票收益率预测回归表)<br>**Table A6** (`tableA6.tex`), **Table A9** (`tableA9.tex`)<br>**Table A10** (`tableA10panelA/B/C.tex`) | ~2 秒 |
| `part3a_emp_graphs_irf.py` | `misc/income_returns_emp_graphs.m`<br>`misc/impulse_resp_to_re_inno.m` | **Figure 2** (`figure2.pdf`), **Figure 5** (`figure5.pdf`)<br>**Figure 6** (`figure6.pdf`), **Figure A1** (`figureA1.pdf`) | ~2 秒 |
| `part3b_idrisk_calib.py` + `idrisk/fourier.py` + `idrisk/calib_moments.py` | `idrisk_calib/idio_and_perma_risk_dist.m`<br>`fourier_inversion/*.m` | **Figure 3** (`figure3.pdf`), **Figure 4** (`figure4.pdf`)<br>**Table 1** (`table1.tex`), **Table 3** (`table3.tex`)<br>**Table A1, A2, A7, A8** (`tableA1/A2/A7/A8.tex`) | ~26 秒 |
| `part3c_projection_model.py` + `projection/*.py` | `projection_solution/run_solution.m`<br>`setup_grid.m`, `nwspgr.m`, `solve_for_valuation_ratios.m`, `run_simulation.m` | **Table 2** (`table2.tex`), **Table 4** (`table4.tex`，资产定价核心定量结果)<br>**Table A11** (`tableA11.tex`)<br>**Figure A2** (`figureA2.pdf`), **Figure A3** (`figureA3.pdf`) | ~24 秒 |

---

## 三、后续拓展修改入口指南

- **实证资产定价拓展（更换预测变量、样本区间、多因子控制）**：直接修改 `part2_empirical_stata.py` 中的 `run_predictability()` 与 `run_bivariate()`。
- **更换个体收入矩或灾难分布（Poisson-Gamma 混合跳过程）**：修改 `part3b_idrisk_calib.py` 与 `idrisk/calib_moments.py`。
- **资产定价模型参数敏感性或新反事实实验（风险厌恶 $\gamma$、EIS $\psi$、跳跃强度 $\lambda_0, \lambda_1$）**：修改 `part3c_projection_model.py` 中 `run_projection_model()` 的参数字典即可。
