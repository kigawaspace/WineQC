# WineQC 葡萄酒品质预测与漂移监测

## 1. 运行环境

- 原型：Edge 或 Chrome，离线使用，无需服务器或 Python。
- 训练：Python 3.10.18，CPU 即可，依赖见 code/requirements.txt。
- 测试：Node.js 24.14.1。浏览器端到端测试另需 Playwright 和 Edge/Chrome。
- 绘图：可选 matplotlib==3.10.6。

## 2. 项目结构

| 路径 | 内容 |
| --- | --- |
| code/ | 数据准备、模型训练、评测、优化、离线网页构建及测试 |
| cmd/02_WineQC.cmd | Windows 启动脚本 |
| outputs/app/ | 可直接运行的 HTML、CSV 样例及核验数据 |
| outputs/test/20261230_214909_468926/ | 正式评测的复现所需记录及 E6 权重 |
| outputs/optimization/20261230_220220/ | E10 复现所需记录、E6 权重和融合参数 |
| data/raw/ | 原始数据下载位置，首次训练时自动创建 |

## 3. 运行原型

双击 cmd/02_WineQC.cmd 或直接用浏览器打开 outputs/app/WineQC.html。CSV 导入使用同目录模板。页面可独立离线推理，默认 E6 为特征增强 XGBoost 跨品类迁移续训模型，E10 为迁移模型与逻辑回归的加权融合模型。

## 4. 训练与复现

数据集：[UCI Wine Quality](https://doi.org/10.24432/C56S3T)，Cortez 等（2009），CC BY 4.0。训练代码自动获取 [原始压缩包](https://archive.ics.uci.edu/static/public/186/wine+quality.zip)。离线时手动下载并完整保存为 data/raw/wine+quality.zip（不要解压后重打包）。网页中的测试样例、参考数据及核验数据也来自该数据集，经过清洗、分组和提取。

在仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code/requirements.txt
.\.venv\Scripts\python.exe code/experiment.py audit
.\.venv\Scripts\python.exe code/experiment.py dev
.\.venv\Scripts\python.exe code/experiment.py test
```

每次输出独立的时间戳目录。五个种子为11、22、33、44、55。红葡萄酒标注预算为50、100、200、400。E6白葡萄酒训练100棵树，再以100条红葡萄酒记录续训20棵树。运行以下命令，将实际 test 目录名代入：

```powershell
$base = (Get-ChildItem outputs/test -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe code/check_results.py $base
.\.venv\Scripts\python.exe -m pip install matplotlib==3.10.6
.\.venv\Scripts\python.exe code/analyze_results.py $base
$env:WINEQC_BASELINE = $base
.\.venv\Scripts\python.exe code/optimize.py
$opt = (Get-ChildItem outputs/optimization -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe code/compare_followup.py $opt
.\.venv\Scripts\python.exe code/export_fusion.py $opt
$env:WINEQC_OPTIMIZATION = $opt
.\.venv\Scripts\python.exe code/build_app.py
Remove-Item Env:WINEQC_BASELINE,Env:WINEQC_OPTIMIZATION
```

上述环境变量可显式指定新训练目录。未设置时，构建和优化脚本使用仓库中的固定复现实验记录。网页构建依赖原始 UCI 压缩包，并校验 SHA-256。

## 5. 测试

```powershell
node code/test_app.cjs
node code/acceptance.cjs
node code/drift_stress.cjs
# 可选：浏览器交互测试（需本机 Edge 或 Chrome）
npm install --no-save playwright
node code/browser_check.cjs
```

页面测试固定核验种子11的模型与示例数据。重新训练若因环境差异出现不同结果，需更新对应核验数据和期望指标。原型面向红葡萄酒人工品鉴优先级安排，风险分数不可用于食品安全放行。
