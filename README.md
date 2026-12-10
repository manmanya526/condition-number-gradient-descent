# 从等高线到条件数：梯度下降收敛速率的几何解释与定量预测

《动手学机器学习》第4章线性回归实验的深入研究。主体来源为4.5节梯度下降实验，同时拓展4.3节特征标准化、4.6节学习率实验及习题（4）的损失曲面与轨迹可视化。

本研究不把教材没有的条件数推导冒充原实验内容，而是在原有MSE与梯度更新公式上继续推导并实验验证：

- 等高线长短轴之比：`sqrt(kappa)`；
- 收敛边界：`0 < eta < 2 / lambda_max`；
- 最优固定步长：`eta_star = 2 / (lambda_max + lambda_min)`；
- 最优步长下每步误差压缩因子：`rho = (kappa - 1) / (kappa + 1)`；
- 达到相对误差`epsilon`的轮数上界：`ceil(log(1/epsilon) / log(1/rho))`，大条件数时约为`(kappa/2)*log(1/epsilon)`。

## 文件

- `t2_condition_number_gd.py`：四组实验的完整可运行源码，不依赖Jupyter。
- `verify_theory.py`：不联网的理论恒等式与边界单元核验。
- `t2_results.json`：本机重跑得到的关键实测数值；为便于阅读，GitHub版本省略较长的曲线采样序列，完整曲线由代码重跑生成。
- `requirements.txt`：本次运行使用的精确依赖版本。
- `REPORT.md`：报告摘要、关键结果表和真实参考文献。

运行后在`t2_figures/`生成4张图。仓库中不包含自动下载的数据缓存。

## 复现

```powershell
python -m pip install -r requirements.txt
python verify_theory.py
python t2_condition_number_gd.py
```

首次运行真实数据实验时，`fetch_california_housing()`需要联网下载公开数据；之后使用scikit-learn缓存。随机种子固定为`20261209`。实验一只需NumPy/Matplotlib，实验三、四需要scikit-learn。

## 本次实测摘要

1. 5维二次问题，条件数从1扫到10000，达到相对参数误差`1e-6`的实测轮数与理论值之比为0.818至1.000；在`kappa >= 50`区间的双对数拟合斜率为0.988。
2. California Housing训练集含截距共9列。未标准化时`kappa = 5.755e10`，20000轮后相对参数误差仍为0.999993；标准化后`kappa = 45.895`，实测279轮达到`1e-6`，理论上界为317轮。
3. 标准化后的最终训练RMSE为0.7218806806，与最小二乘参照一致；测试RMSE约0.7332954977。
4. 学习率最低点位于`0.98 eta_crit`，与理论值`kappa/(kappa+1) = 0.978676`一致。`eta = eta_crit`时误差停在振荡平台；`eta = 1.002 eta_crit`时20000轮后相对误差达`6.267e32`。

墙钟时间受本机环境影响，仅保留在JSON中作单次运行记录，不作为算法复杂度结论。所有确定性数值均来自脚本实际运行，并非根据预期结果填写。

## 结论适用范围

结论针对满秩二次损失上的全批量、固定学习率梯度下降。不能直接外推为SGD/MBGD、非凸神经网络或所有数据集的加速比。真实数据的极端条件数与其尺度、截距和变量相关结构有关。

## 参考依据

- 张伟楠、赵寒烨、俞勇：《动手学机器学习》，人民邮电出版社，2023，第4章，33–45页。
- Yurii Nesterov, *Introductory Lectures on Convex Optimization: A Basic Course*, Kluwer Academic Publishers, 2004，定理2.1.14。
- Stephen Boyd and Lieven Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004，第9.1.2节与第9.3节。作者公开版：https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
- scikit-learn官方`fetch_california_housing`文档：https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
