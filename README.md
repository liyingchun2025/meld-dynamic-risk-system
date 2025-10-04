```markdown
# MELD 动态风险预警系统

> 基于 MIMIC-IV 数据库的肝功能动态评估与临床预警模型

## 项目简介

构建基于 MELD 评分的动态风险预警系统，利用 ICU 患者入院 72 小时内多次实验室数据（胆红素、INR、肌酐），实现：

- ✅ 基线 MELD 分析（首次评分）
- 🔁 动态变化分析（ΔMELD、斜率）
- 🧠 潜类别轨迹分型（GMM）
- ⚠️ 自动预警引擎（实时分类 + 临床建议）
- 📊 可视化与可解释性（SHAP、ROC、KM 曲线）

适用于肝病重症患者的早期识别、风险分层与干预支持。

## 项目结构

```
passage1/
├── meld_static_analysis.py
├── meld_dynamic_analysis.py
├── meld_risk_engine.py
│
├── output/
│   ├── fig1_first_meld_distribution_adjusted.png
│   ├── fig2_first_meld_vs_mortality_adjusted.png
│   ├── fig3_meld_trajectories_sample.png
│   ├── fig4_delta_meld_vs_mortality.png
│   ├── auc_comparison_static_vs_dynamic.png
│   ├── gmm_trajectory_clusters.png
│   ├── km_survival_by_gmm_group.png
│   ├── shap_summary.png
│   └── shap_importance.png
│
├── data/
│   ├── mimic_iv_first_meld_analysis_adjusted.csv
│   ├── mimic_iv_meld_dynamic_features.csv
│   ├── table1_baseline_by_first_meld_adjusted.csv
│   └── table2_dynamic_meld_summary.csv
│
├── models/
│   ├── gmm_model.pkl
│   ├── gmm_scaler.pkl
│   ├── gmm_time_points.npy
│   └── gmm_cluster_centers.npy
│
├── requirements.txt
└── README.md
```

## 技术栈

- DuckDB, pandas, numpy
- scipy, lifelines
- scikit-learn (GMM, Random Forest)
- SHAP, matplotlib, seaborn
- joblib, numpy.save

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置数据库路径

```python
db_path = r'd:\db\mimic4.duckdb'  # 修改为实际路径
```

### 3. 执行流程

#### (1) 静态 MELD 分析

```bash
python meld_static_analysis.py
```

输出：首次 MELD 分布、死亡率、AUC、ROC、table1。

#### (2) 动态 MELD 分析 + 模型训练

```bash
python meld_dynamic_analysis.py
```

输出：ΔMELD、斜率、GMM 模型（保存至 `models/`）、SHAP、KM 曲线。

#### (3) 部署预警引擎（无需数据库）

```bash
python meld_risk_engine.py
```

> ✅ 不连接数据库，仅加载模型，用于临床实时预警。

## 核心功能

### 混杂因素排除

| 排除项 | 说明 |
|-------|------|
| 肝移植患者 | 避免 MELD 分配偏倚 |
| 华法林使用者 | 防止 INR 人为升高 |
| 临终关怀患者 | 排除非急性干扰 |
| 不完整 MELD 三要素 | 确保有效评分 |
| 首次测量 >48h | 保证基线代表性 |

### 动态特征工程

| 特征 | 公式 |
|------|------|
| ΔMELD | Peak MELD - Baseline MELD |
| Slope (per day) | ΔMELD / Duration (days) |
| Trajectory Cluster | GMM 分型（3 类） |

### GMM 轨迹分型

| 组别 | 模式 | 临床意义 |
|------|------|----------|
| Group 1 | 缓慢持续恶化 | 亚急性失代偿，需监测 |
| Group 2 | 快速急剧恶化 | 急性肝衰竭样，紧急干预 |
| Group 3 | 先恶化后改善 | 治疗响应型，继续方案 |

## 主要结果

### 静态 MELD（调整后）

| MELD 分组 | 死亡率 |
|----------|--------|
| <15 | 5.3% |
| 15–19 | 12.1% |
| 20–29 | 18.7% |
| ≥30 | 26.4% |

- **AUC = 0.691**（预测院内死亡）

### 动态指标 AUC 对比

| 指标 | AUC |
|------|-----|
| Baseline MELD | 0.691 |
| Peak MELD | 0.723 |
| **ΔMELD** | **0.745** ✅ |
| Slope | 0.738 |

> **ΔMELD 是最优单变量预测因子**

## 临床预警示例

```
==================================================
✅ MELD 动态预警系统输出
==================================================
📌 轨迹类型: 1 - 快速急剧恶化（急性肝衰样）
📊 动态特征: {'measurements': 5, 'time_span_hours': 72.0, 'baseline_meld': 18.2, 'peak_meld': 29.6, 'delta_meld': 11.4, 'slope_per_day': 15.2}
🚨 报警: ΔMELD>5=True, Slope>10=True

💡 建议:
🔴 急剧恶化型
⚠️ 高度警惕急性肝衰竭
• 立即多学科会诊
• 评估人工肝支持

📋 报告:
【MELD动态风险评估】
患者于ICU入院后72.0小时内完成5次评估。
初始MELD=18.2，最高达29.6，ΔMELD=11.4，每日斜率已超过10分/天。
轨迹类型：快速急剧恶化。
⚠️ 存在显著恶化趋势，需紧急干预。
```

