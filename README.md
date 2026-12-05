# 电商用户行为分析与购买预测系统

基于 50 万条电商客户快照，查看用户与渠道分布，比较四种购买状态分类模型，并演示单条、批量预测及 SHAP 解释。

## 仓库内容

- `app.py` 和 `pages/` 提供七个 Streamlit 页面，覆盖数据质量、行为洞察、特征实验、模型评测、原生 SHAP 解释和购买预测。
- `notebook/` 包含清洗、训练、评估和图表逻辑，以及清除了运行输出的 Notebook。
- `tests/test_portfolio.py` 是回归测试源码，用于验证页面加载、筛选、单条与批量预测一致性和 SHAP。测试运行所需的数据与模型通过下方步骤在本地准备。

仓库提供代码和复现步骤。原始客户记录、训练产物、实验数据库、运行日志及本地环境均保存在本地。

## 准备数据

1. 从 [Kaggle 数据集页面](https://www.kaggle.com/datasets/gauthamvijayaraj/customer-purchase-behavior-dataset-e-commerce/data) 获取数据，并遵循数据来源页的许可条款。
2. 在仓库根目录下创建 `data/raw/`，将客户快照 CSV 放到 `data/raw/customerData_500k.csv`。请按 [数据字段说明](./客户购买行为数据集（电子商务）_readme.md) 核对字段。
3. 下面的训练命令会在本地生成模型和报告，再启动页面。

## 本地启动

在项目目录打开 PowerShell。环境和安装缓存均可写在当前 D 盘项目内。推荐 Python 3.13。

```powershell
python -m venv .venv
New-Item -ItemType Directory -Force .local\temp | Out-Null
$env:TEMP = (Resolve-Path .local\temp).Path
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path (Get-Location).Path '.local\pip-cache'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook.train_models
.\.venv\Scripts\python.exe -m streamlit run app.py
```

第二次启动可直接运行最后一条命令。训练阶段生成 `notebook/result/portfolio/`，其中有最新实验指针、模型包和独立的 MLflow 数据库。运行过程中会写入新实验和模型版本。应用把同一次实验的模型与报告一起加载。

## 实验口径

- 先做确定性字段校验和去重。负数购买次数、停留时长、入驻年限和最近购买天数属于非法记录，剔除数量在数据质量页公开。
- 随机种子固定为 42，80% 用于训练，20% 用于最终测试。训练部分内默认分层抽取 10 万条做相同的 5 折对照，以控制本机调参时间。
- 比较原始字段、四组派生特征及其组合。编码和逻辑回归标准化在每个训练折内拟合。对入选的多组组合记录逐组移除对照。
- 对逻辑回归、决策树、随机森林和 XGBoost 各跑 8 个 Optuna 试验，按内部验证 ROC-AUC 选择模型和配置。完整训练集用于最终拟合，四个固定配置的测试表现用于报告。网页展示按验证结果选定的注册模型。
- 原始数据为客户快照，记录未附事件时间或预测观察窗。指标衡量快照中的二分类表现。预测结果和 SHAP 贡献均以当前输入定义和样本支持为限。

本机交付实验的训练集有 378,052 条，测试集有 94,513 条。五折验证选中 XGBoost，最终测试 ROC-AUC 为 0.98123、F1 为 0.91334。候选派生特征在验证结果中的增益未达到预设的 0.0005 AUC 门槛，最终配置使用原始字段。模型与各折数据可从模型评测页查询。

在项目目录可启动本机 MLflow 页面：

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///notebook/result/portfolio/tracking.sqlite --port 5000
```

## 功能演示

1. **数据质量**查看清洗数量、字段原因与清洗后样本，下载字段审计。
2. **行为洞察**按地区、来源渠道和客群筛选，切换七张图，展开业务解读。
3. **模型实验**查看特征对照、各折指标、四种模型、混淆矩阵、Optuna 与模型注册记录。
4. **模型解释和购买预测**查看训练样本的 SHAP 汇总，填写一条客户记录或用页面提供的 CSV 模板批量预测。批量结果可下载，非法行保留对应的错误字段。

在作品集中引用本项目时，建议收录行为洞察、特征对照和单样本 SHAP 三张截图及本地演示录屏，并按实际分工说明个人贡献。

在训练完成后运行回归验证：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 来源

原始数据见项目内的数据集说明，数据集标注为 CC BY-NC。图表运行时使用 Apache ECharts 5.6.0，随附授权和声明位于 `static/portfolio-echarts/`。
