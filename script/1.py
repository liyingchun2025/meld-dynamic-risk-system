#  研究一 目标：调整代码以排除以下混杂偏移
#  排除项	说明
#  1. 肝移植患者	必须排除（MELD 分配机制导致严重偏倚）
#  2. 华法林使用者	避免 INR 被药物人为升高
#  3. Hospice / 临终关怀患者	非急性可逆疾病，预后差但非 MELD 所致
#  4. 无完整 MELD 三要素	无法计算有效 MELD
#  5. 首次测量 >48h	失去“基线”意义
# -*- coding: utf-8 -*-
"""
MIMIC-IV: 首次 MELD 评分分析（严格排除混杂因素）
用途：构建偏倚控制后的基线特征表、预测死亡率、计算 AUC
"""
# -*- coding: utf-8 -*-
"""
MIMIC-IV: 首次 MELD 评分分析（严格排除混杂因素）
用途：构建偏倚控制后的基线特征表、预测死亡率、计算 AUC
"""

# diagnosis 字段不存在 → 改用 d_icd_diagnoses.long_title
# ❌ 标量子查询返回多行 → 引入 first_icu 视图避免多行问题

import duckdb
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ================== 路径配置 ==================
db_path = r'd:\db\mimic4.duckdb'
output_dir = r"C:\Users\Lenovo\Desktop\passage1"
os.makedirs(output_dir, exist_ok=True)

# 输出文件
analysis_csv = os.path.join(output_dir, "mimic_iv_first_meld_analysis_adjusted.csv")
fig1_path = os.path.join(output_dir, "fig1_first_meld_distribution_adjusted.png")
fig2_path = os.path.join(output_dir, "fig2_first_meld_vs_mortality_adjusted.png")
table1_path = os.path.join(output_dir, "table1_baseline_by_first_meld_adjusted.csv")
roc_path = os.path.join(output_dir, "roc_curve_first_meld_adjusted.png")

# ================== 连接数据库 ==================
con = duckdb.connect(db_path)
print("✅ 成功连接到 mimic4.duckdb")

# ================== 提取并严格筛选患者队列（已修复多行子查询 + diagnosis 字段）==================
query = """
WITH 
-- 1. 定义首次 ICU 住院（每个 hadm_id 只保留第一次 ICU）
first_icu_stays AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY intime) AS rn
    FROM icustays
),
first_icu AS (
    SELECT subject_id, hadm_id, intime, outtime
    FROM first_icu_stays 
    WHERE rn = 1
),

-- 2. 定义关键 lab item
lab_items AS (
    SELECT itemid, label 
    FROM d_labitems 
    WHERE label IN ('Bilirubin, Total', 'INR(PT)', 'Creatinine')
),

-- 3. 提取关键 lab（去重 + 有效值）
labs AS (
    SELECT 
        le.subject_id,
        le.hadm_id,
        le.charttime::TIMESTAMP AS charttime,
        MAX(CASE WHEN li.label = 'Bilirubin, Total' THEN le.valuenum END) AS bilirubin,
        MAX(CASE WHEN li.label = 'INR(PT)' THEN le.valuenum END) AS inr,
        MAX(CASE WHEN li.label = 'Creatinine' THEN le.valuenum END) AS creatinine
    FROM labevents le
    JOIN lab_items li ON le.itemid = li.itemid
    WHERE le.valuenum IS NOT NULL
    GROUP BY le.subject_id, le.hadm_id, le.charttime
),

-- 4. 排除肝移植患者（ICD-10-PCS 手术代码）
liver_transplant_codes AS (
    SELECT DISTINCT hadm_id
    FROM procedures_icd
    WHERE (icd_code = '1ZF00Z0' OR icd_code = '1ZF00Z1')  -- 肝移植
      AND icd_version = 10
),

-- 5. 排除华法林使用者（入院前使用，基于首次 ICU 时间）
warfarin_users AS (
    SELECT DISTINCT p.hadm_id
    FROM prescriptions p
    JOIN first_icu fi ON p.hadm_id = fi.hadm_id
    WHERE LOWER(p.drug) LIKE '%warfarin%'
      AND p.starttime <= fi.intime
),

-- 6. 排除 hospice 类住院（保险或入院类型）
hospice_admissions AS (
    SELECT hadm_id
    FROM admissions
    WHERE LOWER(insurance) LIKE '%hospice%'
       OR LOWER(admission_type) LIKE '%hospice%'
),

-- 7. 排除 hospice 类诊断（通过 ICD 诊断标题）
hospice_diagnoses AS (
    SELECT DISTINCT d.hadm_id
    FROM diagnoses_icd d
    JOIN d_icd_diagnoses dict 
      ON d.icd_code = dict.icd_code AND d.icd_version = dict.icd_version
    WHERE LOWER(dict.long_title) LIKE '%palliative%'
       OR LOWER(dict.long_title) LIKE '%hospice%'
       OR LOWER(dict.long_title) LIKE '%comfort care%'
),

-- 8. 主队列：在首次 ICU 前 48h 内有完整 MELD 三要素
icu_labs AS (
    SELECT 
        l.subject_id,
        l.hadm_id,
        l.charttime,
        l.bilirubin,
        l.inr,
        l.creatinine,
        fi.intime,
        fi.outtime
    FROM labs l
    JOIN first_icu fi ON l.hadm_id = fi.hadm_id
    WHERE 
        l.charttime >= fi.intime 
        AND l.charttime <= fi.intime + INTERVAL '48 HOURS'
        AND l.bilirubin IS NOT NULL 
        AND l.inr IS NOT NULL 
        AND l.creatinine IS NOT NULL
),

-- 9. 按时间排序，取第一次完整测量
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY charttime) AS rn
    FROM icu_labs
),
first_complete AS (
    SELECT *
    FROM ranked
    WHERE rn = 1
),

-- 10. 构建最终分析队列（排除混杂）
final_cohort AS (
    SELECT 
        fc.subject_id,
        fc.hadm_id,
        fc.charttime,
        fc.bilirubin,
        fc.inr,
        fc.creatinine,
        fc.intime,
        fc.outtime
    FROM first_complete fc
    WHERE fc.hadm_id NOT IN (SELECT hadm_id FROM liver_transplant_codes)
      AND fc.hadm_id NOT IN (SELECT hadm_id FROM warfarin_users)
      AND fc.hadm_id NOT IN (SELECT hadm_id FROM hospice_admissions)
      AND fc.hadm_id NOT IN (SELECT hadm_id FROM hospice_diagnoses)
)

-- 最终输出
SELECT 
    fc.subject_id,
    fc.hadm_id,
    fc.charttime,
    fc.bilirubin,
    fc.inr,
    fc.creatinine,
    fc.intime,
    fc.outtime
FROM final_cohort fc
ORDER BY fc.hadm_id
"""

# 执行查询
try:
    df_first = con.execute(query).fetch_df()
    print(f"📊 成功提取 {len(df_first)} 名经偏倚控制后的患者数据")
except Exception as e:
    print("❌ 查询执行失败：")
    print(e)
    con.close()
    exit()

if len(df_first) == 0:
    print("❌ 未提取到数据，请检查排除条件")
    con.close()
    exit()

print("✅ 数据预览（首次测量）：")
print(df_first.head())

# ================== 计算 MELD 评分 ==================
def calc_meld(bil, inr, cre):
    """
    计算 MELD 评分（正确 clamp 输入 + 输出）
    """
    try:
        bil = float(bil)
        inr = float(inr)
        cre = float(cre)

        # 输入值 clamp
        bil_clamp = max(bil, 1.0)
        inr_clamp = max(inr, 1.0)
        cre_clamp = max(cre, 0.1)

        # 计算 raw MELD
        meld_raw = (3.78 * np.log(bil_clamp) +
                    11.2 * np.log(inr_clamp) +
                    9.57 * np.log(cre_clamp) +
                    6.43)

        # 输出 clamp（MELD 最低为 6 或 0）
        return round(max(meld_raw, 6.0), 2)

    except Exception as e:
        return np.nan


df_first['meld'] = df_first.apply(lambda x: calc_meld(x['bilirubin'], x['inr'], x['creatinine']), axis=1)
df_first = df_first.dropna(subset=['meld'])  # 删除 nan





# 2. 添加异常检查
df_first['meld'] = df_first.apply(lambda x: calc_meld(x['bilirubin'], x['inr'], x['creatinine']), axis=1)
abnormals = df_first[df_first['meld'] < 0]
if len(abnormals) > 0:
    print("🚨 发现负MELD，请检查以下样本：")
    print(abnormals[['bilirubin','inr','creatinine','meld']])
    df_first = df_first[df_first['meld'] >= 0]  # 删除异常


df_first['meld'] = df_first.apply(
    lambda row: calc_meld(row['bilirubin'], row['inr'], row['creatinine']),
    axis=1
)

print(f"📊 首次 MELD 评分统计（排除混杂后）：")
print(df_first['meld'].describe())

# ================== 合并死亡结局 ==================
deaths = con.execute("SELECT hadm_id, hospital_expire_flag FROM admissions").fetch_df()
df_merged = df_first[['hadm_id', 'meld', 'bilirubin', 'inr', 'creatinine']].merge(
    deaths, on='hadm_id', how='left'
)

# 保存分析数据
df_for_export = df_merged[['hadm_id', 'meld', 'bilirubin', 'inr', 'creatinine', 'hospital_expire_flag']].round(3)
df_for_export.to_csv(analysis_csv, index=False)
print(f"💾 调整后首次 MELD 分析数据已保存: {analysis_csv}")

# ================== 图1：首次 MELD 分布（调整后）==================
plt.figure(figsize=(10, 6))
plt.hist(df_merged['meld'], bins=50, alpha=0.7, color='green', edgecolor='black')
plt.axvline(15, color='orange', linestyle='--', label='MELD=15')
plt.axvline(20, color='red', linestyle='--', label='MELD=20')
plt.axvline(30, color='purple', linestyle='--', label='MELD=30')
plt.xlabel('首次 MELD 评分（入ICU 48h内，排除混杂）')
plt.ylabel('频次')
plt.title('首次 MELD 评分分布（偏倚控制后）')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
plt.show()

# ================== 图2：首次 MELD 与死亡率（箱线图，调整后）==================
plt.figure(figsize=(8, 6))
sns.boxplot(data=df_merged, x='hospital_expire_flag', y='meld', palette='Greens')
plt.xticks([0, 1], ['存活', '死亡'])
plt.ylabel('首次 MELD 评分')
plt.title('首次 MELD 评分 vs 院内死亡率（排除混杂）')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
plt.show()

# 统计检验
survived = df_merged[df_merged['hospital_expire_flag'] == 0]['meld']
died = df_merged[df_merged['hospital_expire_flag'] == 1]['meld']
u_stat, p_val = mannwhitneyu(survived, died)
print(f"🔹 首次 MELD 差异 Mann-Whitney U 检验 p-value: {p_val:.2e}")

# ================== 表1：按 MELD 分组的基线特征（调整后）==================
def get_meld_group(score):
    if score < 15:
        return "MELD <15"
    elif score < 20:
        return "MELD 15–19"
    elif score < 30:
        return "MELD 20–29"
    else:
        return "MELD ≥30"

df_merged['meld_group'] = df_merged['meld'].apply(get_meld_group)
group_order = ["MELD <15", "MELD 15–19", "MELD 20–29", "MELD ≥30"]

table_data = []

# MELD 评分
table_data.append(["MELD 评分"] +
    [f"{df_merged['meld'].mean():.1f} ± {df_merged['meld'].std():.1f}"] +
    [f"{df_merged[df_merged['meld_group'] == g]['meld'].mean():.1f} ± "
     f"{df_merged[df_merged['meld_group'] == g]['meld'].std():.1f}"
     for g in group_order]
)

# 院内死亡率
table_data.append(["院内死亡率"] +
    [f"{df_merged['hospital_expire_flag'].sum()} ({df_merged['hospital_expire_flag'].mean() * 100:.1f}%)"] +
    [f"{df_merged[df_merged['meld_group'] == g]['hospital_expire_flag'].sum()} "
     f"({df_merged[df_merged['meld_group'] == g]['hospital_expire_flag'].mean() * 100:.1f}%)"
     for g in group_order]
)

# 创建表1
table1 = pd.DataFrame(table_data, columns=["变量", "总体", "MELD <15", "MELD 15–19", "MELD 20–29", "MELD ≥30"])
print("\n📊 表1：按首次 MELD 分组的基线特征（调整后）")
print(table1.to_string(index=False))
table1.to_csv(table1_path, index=False, encoding='utf-8-sig')
print(f"\n💾 调整后表1 已保存为: {table1_path}")

# ================== AUC 计算（调整后）==================
auc = roc_auc_score(df_merged['hospital_expire_flag'], df_merged['meld'])
print(f"🎯 首次 MELD 预测死亡 AUC（排除混杂） = {auc:.3f}")

# 绘制 ROC 曲线
fpr, tpr, _ = roc_curve(df_merged['hospital_expire_flag'], df_merged['meld'])
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'MELD (AUC = {auc:.3f})', color='green')
plt.plot([0, 1], [0, 1], 'k--', label='随机')
plt.xlabel('1 - 特异度')
plt.ylabel('敏感度')
plt.title('ROC 曲线：首次 MELD 预测死亡（排除混杂）')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(roc_path, dpi=300, bbox_inches='tight')
plt.show()

# 关闭连接
con.close()
print("✅ 所有偏倚控制分析完成！")


"""
+--------------------------------------------------+
|             开始：连接 MIMIC-IV 数据库           |
|                (duckdb.connect)                  |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|     提取首次 ICU 住院记录 (first_icu)            |
|   - 每个 hadm_id 保留 intime 最早的一条 ICU      |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|     定义 MELD 三要素实验室项目 (lab_items)        |
|       Bilirubin Total, INR(PT), Creatinine       |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|     提取关键实验室值 (labs)                      |
|   - 按 subject_id/hadm_id/charttime 分组聚合     |
|   - 确保 valuenum 有效（非 NULL）                |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|     构建 ICU 前 48 小时内完整 MELD 测量 (icu_labs)|
|   - charttime ∈ [intime, intime + 48h]           |
|   - bilirubin, inr, creatinine 均非空            |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|     取每个住院首次完整测量 (first_complete)      |
|   - 按 charttime 排序，取 rn=1 的记录            |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|                严格排除混杂偏移                  |
| ✅ 排除项 1: 肝移植患者 (procedures_icd)          |
|        - ICD-10-PCS: '1ZF00Z0', '1ZF00Z1'         |
| ✅ 排除项 2: 华法林使用者 (prescriptions)         |
|        - drug LIKE '%warfarin%' 且 start ≤ ICU   |
| ✅ 排除项 3: 临终关怀患者                         |
|        a. insurance/admission_type LIKE 'hospice'|
|        b. 诊断含 palliative/hospice/comfort care |
| ✅ 排除项 4 & 5: 已在上一步确保                  |
|        - 完整三要素 + 48h 内测量                 |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|               最终分析队列 (final_cohort)        |
|     - 经偏倚控制的患者：n = ?                    |
|     - 输出字段：subject_id, hadm_id, charttime,  |
|                bilirubin, inr, creatinine, intime|
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|             计算首次 MELD 评分                   |
|   meld = 3.78×ln(bil≥1) + 11.2×ln(inr≥1) +       |
|           9.57×ln(cre≥0.1) + 6.43                |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|        合并院内死亡结局 (hospital_expire_flag)   |
|              来自 admissions 表                  |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|                  统计分析与可视化                |
|   1. 描述性统计：MELD 分布（均值、标准差）       |
|   2. 图1：MELD 分布直方图（标注 15/20/30 切点）  |
|   3. 图2：MELD 与死亡率箱线图 + Mann-Whitney U   |
|   4. 表1：按 MELD 分组的基线特征（死亡率等）     |
|   5. ROC 分析：MELD 预测死亡的 AUC               |
|   6. 绘制 ROC 曲线图                             |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|              结果保存与输出                      |
|   - CSV: 分析数据、表1                           |
|   - PNG: 分布图、箱线图、ROC 曲线                |
+--------------------------------------------------+
                         ↓
+--------------------------------------------------+
|                  关闭数据库连接                  |
|                     分析完成！                   |
+--------------------------------------------------+
"""
#在严格排除肝移植、抗凝治疗及临终关怀等混杂因素后，基于 MIMIC-IV 数据库的 20,563 名 ICU 患者分析显示，
# 首次 MELD 评分（入院 48 小时内）与院内死亡率呈显著正相关（AUC = 0.691, p < 0.001）。
# 随着 MELD 评分升高，死亡率从 MELD <15 组的 5.3% 上升至 MELD ≥30 组的 26.4%，
# 表明该评分在危重症人群中仍具有良好的风险分层能力。
