# =============================================
# Data Analytics Project 2 - Exploratory Data Analysis (EDA)
# Batch: 2026 | Powered by DecodeLabs
# =============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# =============================================
# SECTION 1: DATA LOADING & INITIAL INSPECTION
# =============================================

# Load dataset (Replace 'your_dataset.csv' with actual file)
# For demonstration, creating a sample dataset
np.random.seed(42)

# Sample dataset creation (replace with your actual data loading)
data = {
    'CustomerID': range(1, 1001),
    'Age': np.random.normal(35, 12, 1000).astype(int),
    'Income': np.random.normal(55000, 15000, 1000).astype(int),
    'SpendingScore': np.random.randint(1, 100, 1000),
    'AnnualSpend': np.random.normal(2500, 800, 1000).astype(int),
    'YearsWithCompany': np.random.exponential(3, 1000).astype(int),
    'Churn': np.random.choice([0, 1], 1000, p=[0.8, 0.2]),
    'Gender': np.random.choice(['Male', 'Female'], 1000),
    'City': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix'], 1000)
}

df = pd.DataFrame(data)

# Add some outliers for demonstration
df.loc[10, 'Income'] = 250000
df.loc[25, 'AnnualSpend'] = 15000
df.loc[50, 'Age'] = 85

print("="*60)
print("PROJECT 2: EXPLORATORY DATA ANALYSIS")
print("="*60)

# Task 1.1: Load and inspect data
print("\n[1] DATA OVERVIEW")
print("-"*40)
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nLast 5 rows:")
print(df.tail())
print(f"\nColumn Data Types:")
print(df.dtypes)
print(f"\nDataset Info:")
print(df.info())

# =============================================
# SECTION 2: BASIC STATISTICS (Mean, Median, Count)
# =============================================

print("\n[2] DESCRIPTIVE STATISTICS")
print("-"*40)

# Task 2.1: Calculate basic statistics for numerical columns
print("\nSummary Statistics for Numerical Columns:")
print(df.describe())

# Task 2.2: Individual statistics
print("\nDetailed Statistics:")
numerical_cols = df.select_dtypes(include=[np.number]).columns

for col in numerical_cols:
    print(f"\n{col}:")
    print(f"  Count: {df[col].count()}")
    print(f"  Mean: {df[col].mean():.2f}")
    print(f"  Median: {df[col].median():.2f}")
    print(f"  Mode: {df[col].mode().iloc[0] if not df[col].mode().empty else 'N/A'}")
    print(f"  Std Dev: {df[col].std():.2f}")
    print(f"  Min: {df[col].min()}")
    print(f"  Max: {df[col].max()}")
    print(f"  Range: {df[col].max() - df[col].min()}")

# =============================================
# SECTION 3: DISTRIBUTION ANALYSIS (Five-Number Summary)
# =============================================

print("\n[3] FIVE-NUMBER SUMMARY & DISTRIBUTION")
print("-"*40)

def five_number_summary(data, column):
    """Calculate five-number summary"""
    q1 = data[column].quantile(0.25)
    q2 = data[column].quantile(0.50)  # median
    q3 = data[column].quantile(0.75)
    iqr = q3 - q1
    
    print(f"\n{column}:")
    print(f"  Minimum: {data[column].min()}")
    print(f"  Q1 (25th): {q1:.2f}")
    print(f"  Median (Q2): {q2:.2f}")
    print(f"  Q3 (75th): {q3:.2f}")
    print(f"  Maximum: {data[column].max()}")
    print(f"  IQR: {iqr:.2f}")
    
    return {'min': data[column].min(), 'q1': q1, 'median': q2, 'q3': q3, 'max': data[column].max(), 'iqr': iqr}

print("\nFive-Number Summary for Key Columns:")
for col in ['Age', 'Income', 'SpendingScore', 'AnnualSpend']:
    five_number_summary(df, col)

# =============================================
# SECTION 4: OUTLIER DETECTION (IQR & Z-Score Methods)
# =============================================

print("\n[4] OUTLIER DETECTION")
print("-"*40)

# Task 4.1: IQR Method
def detect_outliers_iqr(data, column):
    """Detect outliers using IQR method"""
    q1 = data[column].quantile(0.25)
    q3 = data[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    
    print(f"\n{column} - IQR Method:")
    print(f"  Lower Bound: {lower_bound:.2f}")
    print(f"  Upper Bound: {upper_bound:.2f}")
    print(f"  Number of Outliers: {len(outliers)}")
    print(f"  Percentage: {(len(outliers)/len(data))*100:.2f}%")
    
    if len(outliers) > 0:
        print(f"  Outlier Values: {outliers[column].tolist()[:10]}")  # Show first 10
    
    return outliers

# Task 4.2: Z-Score Method
def detect_outliers_zscore(data, column, threshold=3):
    """Detect outliers using Z-Score method"""
    z_scores = np.abs(stats.zscore(data[column].dropna()))
    outliers = data[np.abs(stats.zscore(data[column])) > threshold]
    
    print(f"\n{column} - Z-Score Method (threshold={threshold}):")
    print(f"  Number of Outliers: {len(outliers)}")
    print(f"  Percentage: {(len(outliers)/len(data))*100:.2f}%")
    
    return outliers

print("\nOutlier Detection Results:")
for col in ['Age', 'Income', 'AnnualSpend']:
    detect_outliers_iqr(df, col)
    detect_outliers_zscore(df, col)

# =============================================
# SECTION 5: CORRELATION ANALYSIS
# =============================================

print("\n[5] CORRELATION ANALYSIS")
print("-"*40)

# Task 5.1: Pearson Correlation Matrix
print("\nPearson Correlation Matrix:")
correlation_matrix = df[numerical_cols].corr()
print(correlation_matrix)

# Task 5.2: Strong correlations
print("\nStrong Correlations (|r| > 0.3):")
strong_correlations = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        corr_value = correlation_matrix.iloc[i, j]
        if abs(corr_value) > 0.3:
            strong_correlations.append({
                'Variable1': correlation_matrix.columns[i],
                'Variable2': correlation_matrix.columns[j],
                'Correlation': corr_value
            })
            print(f"  {correlation_matrix.columns[i]} vs {correlation_matrix.columns[j]}: {corr_value:.3f}")

# Task 5.3: Correlation with target variable (Churn)
if 'Churn' in df.columns:
    print("\nCorrelation with Churn:")
    churn_corr = df[numerical_cols].corrwith(df['Churn'])
    print(churn_corr.sort_values(ascending=False))

# =============================================
# SECTION 6: TREND IDENTIFICATION
# =============================================

print("\n[6] TREND ANALYSIS")
print("-"*40)

# Task 6.1: Spending patterns by age group
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 25, 35, 45, 60, 100], 
                         labels=['18-25', '26-35', '36-45', '46-60', '60+'])
print("\nAverage Spending by Age Group:")
spending_by_age = df.groupby('AgeGroup')['AnnualSpend'].agg(['mean', 'median', 'count'])
print(spending_by_age)

# Task 6.2: Churn rate by category
if 'Churn' in df.columns:
    print("\nChurn Rate by Age Group:")
    churn_by_age = df.groupby('AgeGroup')['Churn'].mean() * 100
    print(churn_by_age)

# Task 6.3: Income vs Spending relationship
print("\nIncome vs Spending Analysis:")
df['IncomeGroup'] = pd.cut(df['Income'], bins=[0, 30000, 50000, 70000, 100000, 500000],
                            labels=['Low', 'Medium-Low', 'Medium', 'Medium-High', 'High'])
spending_by_income = df.groupby('IncomeGroup')['SpendingScore'].mean()
print(spending_by_income)

# =============================================
# SECTION 7: VISUALIZATIONS
# =============================================

print("\n[7] GENERATING VISUALIZATIONS...")
print("-"*40)

# Set up the plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create a figure with multiple subplots
fig = plt.figure(figsize=(15, 12))

# 7.1: Histogram with KDE (Distribution)
ax1 = fig.add_subplot(2, 3, 1)
sns.histplot(df['Income'], bins=30, kde=True, ax=ax1, color='skyblue')
ax1.set_title('Income Distribution', fontsize=12, fontweight='bold')
ax1.set_xlabel('Income ($)')
ax1.set_ylabel('Frequency')
ax1.axvline(df['Income'].mean(), color='red', linestyle='--', label=f"Mean: ${df['Income'].mean():,.0f}")
ax1.axvline(df['Income'].median(), color='green', linestyle='--', label=f"Median: ${df['Income'].median():,.0f}")
ax1.legend()

# 7.2: Boxplot for outlier visualization
ax2 = fig.add_subplot(2, 3, 2)
sns.boxplot(data=df[['Age', 'Income', 'SpendingScore', 'AnnualSpend']], ax=ax2)
ax2.set_title('Boxplot - Outlier Detection', fontsize=12, fontweight='bold')
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45)

# 7.3: Correlation Heatmap
ax3 = fig.add_subplot(2, 3, 3)
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax3)
ax3.set_title('Correlation Heatmap', fontsize=12, fontweight='bold')

# 7.4: Scatter plot (Income vs Spending)
ax4 = fig.add_subplot(2, 3, 4)
sns.scatterplot(data=df, x='Income', y='SpendingScore', hue='Churn' if 'Churn' in df.columns else None, 
                alpha=0.6, ax=ax4)
ax4.set_title('Income vs Spending Score', fontsize=12, fontweight='bold')
ax4.set_xlabel('Income ($)')
ax4.set_ylabel('Spending Score')

# 7.5: Bar plot - Average by category
ax5 = fig.add_subplot(2, 3, 5)
avg_spending_by_gender = df.groupby('Gender')['AnnualSpend'].mean()
ax5.bar(avg_spending_by_gender.index, avg_spending_by_gender.values, color=['#FF6B6B', '#4ECDC4'])
ax5.set_title('Average Annual Spend by Gender', fontsize=12, fontweight='bold')
ax5.set_ylabel('Annual Spend ($)')
for i, v in enumerate(avg_spending_by_gender.values):
    ax5.text(i, v + 50, f"${v:,.0f}", ha='center', fontweight='bold')

# 7.6: Churn analysis (if available)
ax6 = fig.add_subplot(2, 3, 6)
if 'Churn' in df.columns:
    churn_counts = df['Churn'].value_counts()
    colors_churn = ['#FF6B6B', '#4ECDC4']
    ax6.pie(churn_counts.values, labels=['Active', 'Churned'], autopct='%1.1f%%', 
            colors=colors_churn, startangle=90, explode=(0, 0.05))
    ax6.set_title('Customer Churn Distribution', fontsize=12, fontweight='bold')
else:
    sns.countplot(data=df, x='City', ax=ax6)
    ax6.set_title('Distribution by City', fontsize=12, fontweight='bold')
    ax6.set_xticklabels(ax6.get_xticklabels(), rotation=45)

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Visualizations saved as 'eda_visualizations.png'")

# =============================================
# SECTION 8: KEY INSIGHTS & SUMMARY
# =============================================

print("\n[8] KEY FINDINGS & BUSINESS INSIGHTS")
print("="*60)

print("\nWHAT THE DATA SAYS:")
print("-"*40)

# Calculate key metrics
avg_income = df['Income'].mean()
median_income = df['Income'].median()
income_skew = "right-skewed" if avg_income > median_income else "left-skewed"

print(f"1. Income distribution is {income_skew} (Mean: ${avg_income:,.0f} vs Median: ${median_income:,.0f})")
print(f"2. Average customer age: {df['Age'].mean():.1f} years")
print(f"3. Average spending score: {df['SpendingScore'].mean():.1f}/100")
print(f"4. Annual spend range: ${df['AnnualSpend'].min():,.0f} - ${df['AnnualSpend'].max():,.0f}")

if 'Churn' in df.columns:
    churn_rate = df['Churn'].mean() * 100
    print(f"5. Overall churn rate: {churn_rate:.1f}%")

# Outlier summary
print("\nTHE BUSINESS DIAGNOSIS:")
print("-"*40)

for col in ['Income', 'AnnualSpend', 'Age']:
    outliers_iqr = detect_outliers_iqr(df, col)
    if len(outliers_iqr) > 0:
        print(f"• {col} has {len(outliers_iqr)} high-value outliers requiring investigation")

print("\nRECOMMENDATIONS:")
print("-"*40)
print("1. Target marketing efforts based on high-spending customer segments")
print("2. Investigate outliers for potential fraud or VIP customer opportunities")
print("3. Develop retention strategies for high-churn risk groups")
print("4. Use correlation insights to optimize product recommendations")

# =============================================
# SECTION 9: EXPORT SUMMARY REPORT
# =============================================

print("\n[9] GENERATING SUMMARY REPORT")
print("-"*40)

# Create summary DataFrame
summary_stats = []
for col in numerical_cols:
    stats_dict = {
        'Variable': col,
        'Count': df[col].count(),
        'Mean': round(df[col].mean(), 2),
        'Median': round(df[col].median(), 2),
        'StdDev': round(df[col].std(), 2),
        'Min': df[col].min(),
        'Max': df[col].max(),
        'Q1': round(df[col].quantile(0.25), 2),
        'Q3': round(df[col].quantile(0.75), 2),
        'IQR': round(df[col].quantile(0.75) - df[col].quantile(0.25), 2)
    }
    summary_stats.append(stats_dict)

summary_df = pd.DataFrame(summary_stats)
summary_df.to_csv('eda_summary_report.csv', index=False)
print("✓ Summary report saved as 'eda_summary_report.csv'")

print("\n" + "="*60)
print("PROJECT 2 - EDA COMPLETED SUCCESSFULLY")
print("="*60)
print("\nDeliverables Generated:")
print("1. eda_visualizations.png - Visual analysis charts")
print("2. eda_summary_report.csv - Statistical summary")
print("3. Console output - Complete analysis log")