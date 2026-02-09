"""
QUICK START GUIDE - Binary Classification Example
===================================================

This example shows how to use the dataset descriptor and synthetic data generator
for a binary classification problem (e.g., customer churn, fraud detection, loan default).
"""

# =============================================================================
# PART 1: AT WORK (On your bank machine - NO AI NEEDED)
# =============================================================================

import pandas as pd
import numpy as np
from dataset_descriptor import DatasetDescriptor

# Load your real dataset
# df = pd.read_csv('your_real_data.csv')

# For this example, let's create a sample churn dataset
np.random.seed(42)

# Create sample churn data
n_samples = 1000
churn = np.random.choice([0, 1], n_samples, p=[0.75, 0.25])  # 25% churn rate

data = {
    'customer_id': range(1, n_samples + 1),
    'age': np.where(churn == 1, 
                    np.random.normal(35, 10, n_samples),  # Younger customers churn more
                    np.random.normal(45, 12, n_samples)).clip(18, 80).astype(int),
    'tenure_months': np.where(churn == 1,
                             np.random.normal(12, 8, n_samples),  # Shorter tenure churns more
                             np.random.normal(36, 20, n_samples)).clip(1, 72).astype(int),
    'monthly_charges': np.where(churn == 1,
                                np.random.normal(85, 20, n_samples),  # Higher charges churn more
                                np.random.normal(65, 25, n_samples)).clip(20, 150),
    'total_charges': lambda x: x['tenure_months'] * x['monthly_charges'],
    'contract_type': np.where(churn == 1,
                             np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.7, 0.2, 0.1]),
                             np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.3, 0.3, 0.4])),
    'payment_method': np.random.choice(['Electronic check', 'Credit card', 'Bank transfer', 'Mailed check'], n_samples),
    'target': churn  # This is your target variable for classification
}

df = pd.DataFrame(data)
df['total_charges'] = df['tenure_months'] * df['monthly_charges']

# Add some missing values (realistic scenario)
df.loc[df.sample(frac=0.03).index, 'monthly_charges'] = np.nan
df.loc[df.sample(frac=0.01).index, 'tenure_months'] = np.nan

print("Sample of real data:")
print(df.head(10))
print(f"\nTarget distribution:")
print(df['target'].value_counts())

# Create the descriptor
descriptor = DatasetDescriptor(df, dataset_name='customer_churn_data')

# Analyze the dataset - it will auto-detect the 'target' column
descriptor.analyze()

# Print the verbal summary (you can read this to understand your data)
print("\n" + "="*80)
print("DATASET DESCRIPTION")
print("="*80)
print(descriptor.generate_verbal_summary())

# Save the description files
descriptor.save_description('churn_description', format='both')

print("\n" + "="*80)
print("FILES CREATED:")
print("="*80)
print("✓ churn_description.json - Take this home!")
print("✓ churn_description.txt - Human-readable version")
print("\nNow copy the .json file to your home laptop...")


# =============================================================================
# PART 2: AT HOME (On your personal laptop - WITH AI)
# =============================================================================

print("\n\n" + "="*80)
print("PART 2: GENERATING SYNTHETIC DATA AT HOME")
print("="*80)

from synthetic_data_generator import SyntheticDataGenerator

# Load the description you brought from work
generator = SyntheticDataGenerator('churn_description.json')

# See what will be generated
print(generator.get_description_summary())

# Generate synthetic data - preserves target distribution and relationships!
print("\nGenerating synthetic data...")
synthetic_df = generator.generate(n_rows=2000, preserve_target_distribution=True)

print(f"\nGenerated {len(synthetic_df)} rows")
print("\nSample of synthetic data:")
print(synthetic_df.head(10))

# Verify quality
print("\n" + "="*80)
print("QUALITY CHECK: TARGET DISTRIBUTION")
print("="*80)
print("Original:")
print(f"  Class 0 (no churn): {(df['target']==0).sum()} ({(df['target']==0).sum()/len(df)*100:.1f}%)")
print(f"  Class 1 (churn):    {(df['target']==1).sum()} ({(df['target']==1).sum()/len(df)*100:.1f}%)")

print("\nSynthetic:")
print(f"  Class 0 (no churn): {(synthetic_df['target']==0).sum()} ({(synthetic_df['target']==0).sum()/len(synthetic_df)*100:.1f}%)")
print(f"  Class 1 (churn):    {(synthetic_df['target']==1).sum()} ({(synthetic_df['target']==1).sum()/len(synthetic_df)*100:.1f}%)")

print("\n" + "="*80)
print("QUALITY CHECK: FEATURE-TARGET RELATIONSHIPS")
print("="*80)

# Check if relationships are preserved
print("\nAge by churn status:")
print(f"Original  - No churn: {df[df.target==0]['age'].mean():.1f}, Churn: {df[df.target==1]['age'].mean():.1f}")
print(f"Synthetic - No churn: {synthetic_df[synthetic_df.target==0]['age'].mean():.1f}, Churn: {synthetic_df[synthetic_df.target==1]['age'].mean():.1f}")

print("\nTenure by churn status:")
print(f"Original  - No churn: {df[df.target==0]['tenure_months'].mean():.1f} months, Churn: {df[df.target==1]['tenure_months'].mean():.1f} months")
print(f"Synthetic - No churn: {synthetic_df[synthetic_df.target==0]['tenure_months'].mean():.1f} months, Churn: {synthetic_df[synthetic_df.target==1]['tenure_months'].mean():.1f} months")

print("\nMonthly charges by churn status:")
print(f"Original  - No churn: ${df[df.target==0]['monthly_charges'].mean():.2f}, Churn: ${df[df.target==1]['monthly_charges'].mean():.2f}")
print(f"Synthetic - No churn: ${synthetic_df[synthetic_df.target==0]['monthly_charges'].mean():.2f}, Churn: ${synthetic_df[synthetic_df.target==1]['monthly_charges'].mean():.2f}")

# Save synthetic data
synthetic_df.to_csv('synthetic_churn_data.csv', index=False)
print("\n✓ Saved synthetic data to: synthetic_churn_data.csv")

print("\n" + "="*80)
print("SUCCESS!")
print("="*80)
print("""
You now have synthetic data that:
1. ✅ Has the same churn rate as your real data
2. ✅ Preserves the relationships between features and churn
3. ✅ Can be safely used for ML model development
4. ✅ Contains no real customer information

Use this synthetic data to:
- Train and test ML models
- Share with colleagues or contractors
- Develop ETL pipelines
- Create demos and presentations
- Test production systems

Remember: This is FAKE data for TESTING only. Never use it for:
- Business decisions
- Reporting to stakeholders
- Production predictions
""")
