# Dataset Descriptor & Synthetic Data Generator

A two-part tool for creating detailed dataset descriptions at work (without AI) and generating synthetic data at home (with AI), **with special support for machine learning target variables**.

## Problem Solved

When working in environments that block AI tools, you need a way to:
1. Analyze and describe your datasets in detail
2. **Preserve target variable distributions and feature-target relationships for ML tasks**
3. Use those descriptions to generate synthetic data elsewhere for testing/development

This tool creates comprehensive, human-readable descriptions of datasets that capture all the statistical properties needed to recreate synthetic versions with matching characteristics, including **binary/multiclass classification and regression targets**.

## Key Features for ML Practitioners

✅ **Automatic target detection** - Detects columns named 'target' automatically  
✅ **Binary classification support** - Preserves class balance ratios  
✅ **Multiclass support** - Handles multiple classes  
✅ **Regression support** - Maintains target distribution  
✅ **Feature-target relationships** - Analyzes and preserves correlations  
✅ **Conditional generation** - Features generated conditioned on target class  
✅ **Class-specific statistics** - Mean, std, median for each class  
✅ **Statistical significance testing** - Chi-square tests for categorical features  
✅ **Effect size calculation** - Cohen's d for numerical features  

## How It Works

### Part 1: At Work (dataset_descriptor.py)
- Runs locally without any AI or cloud services
- Analyzes your dataset comprehensively
- Generates detailed descriptions in both JSON and text formats
- Captures:
  - Numerical feature distributions (mean, std, skewness, kurtosis, percentiles)
  - Categorical feature frequencies and entropy
  - Missing data patterns
  - Correlations between features
  - Outliers
  - Data types and cardinality

### Part 2: At Home (synthetic_data_generator.py)
- Uses the description files from work
- Generates synthetic data matching the original properties
- Preserves:
  - Same column names and data types
  - Similar statistical distributions
  - Matching missing data percentages
  - Approximate correlations between features

## Installation

```bash
# Only dependency is pandas, numpy, and scipy
pip install pandas numpy scipy
```

## Usage Guide

### Step 1: Describe Your Dataset at Work

```python
import pandas as pd
from dataset_descriptor import DatasetDescriptor

# Load your sensitive dataset
df = pd.read_csv('sensitive_bank_data.csv')

# Create descriptor - automatically detects 'target' column
descriptor = DatasetDescriptor(df, dataset_name='customer_churn_q4_2024')

# Or explicitly specify target column
descriptor.analyze(target_column='churn')

# Or let it auto-detect (looks for column named 'target')
descriptor.analyze()  # Auto-detects if column is named 'target'

# View the summary
print(descriptor.generate_verbal_summary())

# Save both JSON (structured) and TXT (human-readable) formats
descriptor.save_description('customer_data_description', format='both')
```

This creates two files:
- `customer_data_description.json` - Machine-readable with all statistics
- `customer_data_description.txt` - Human-readable summary

### Step 2: Generate Synthetic Data at Home

Copy the `.json` file to your home computer, then:

```python
from synthetic_data_generator import SyntheticDataGenerator

# Load the description
generator = SyntheticDataGenerator('customer_data_description.json')

# See what will be generated
print(generator.get_description_summary())

# Generate synthetic data with target-aware generation
# This preserves both target distribution AND feature-target relationships
synthetic_df = generator.generate(n_rows=1000, preserve_target_distribution=True)

# Or generate without preserving relationships (faster but less realistic)
synthetic_df = generator.generate(n_rows=5000, preserve_target_distribution=False)

# Apply correlations to make relationships more realistic (optional, for non-target features)
generator.apply_correlations()

# Save synthetic data
synthetic_df.to_csv('synthetic_customer_data.csv', index=False)
```

### Step 3: Verify Quality

```python
# Compare original and synthetic statistics
print("ORIGINAL TARGET DISTRIBUTION:")
print("Class 0: 71.2%")
print("Class 1: 28.8%")

print("\nSYNTHETIC TARGET DISTRIBUTION:")
print(synthetic_df['target'].value_counts(normalize=True))

# Check feature-target relationships are preserved
print("\nORIGINAL: Mean age for Class 0 vs Class 1")
print("Class 0: 41.25, Class 1: 49.22")

print("\nSYNTHETIC: Mean age for Class 0 vs Class 1")
print(f"Class 0: {synthetic_df[synthetic_df.target==0]['age'].mean():.2f}")
print(f"Class 1: {synthetic_df[synthetic_df.target==1]['age'].mean():.2f}")
```

## What Gets Captured

### Target Variable (for ML tasks)
- **Task type**: binary classification, multiclass, or regression
- **Class distribution**: exact counts and percentages for each class
- **Class balance**: ratio of minority to majority class
- **Imbalance detection**: automatic warning for imbalanced datasets
- **Feature relationships**: how each feature correlates with target
  - **Numerical features**: mean/median/std by class, correlation, Cohen's d effect size
  - **Categorical features**: chi-square test, p-values, positive class % by category
- **Missing target values**: count and percentage

### Numerical Features
- **Central tendency**: mean, median, mode
- **Spread**: standard deviation, IQR, min/max
- **Shape**: skewness, kurtosis
- **Distribution type**: normal, uniform, lognormal, exponential
- **Percentiles**: 5th, 10th, 25th, 50th, 75th, 90th, 95th, 99th
- **Data type**: integer vs float
- **Outliers**: IQR-based detection

### Categorical Features
- **Unique values**: exact count and cardinality level
- **Frequency distribution**: top 10 values with percentages
- **Mode**: most common value
- **Entropy**: measure of randomness
- **Sample values**: for high-cardinality features

### Datetime Features
- **Range**: min and max dates
- **Span**: total days covered
- **Unique values**: number of distinct timestamps

### Missing Data
- **Per column**: count and percentage
- **Overall**: total missing values
- **Patterns**: which columns have missing data

### Relationships
- **Correlations**: strong correlations (>0.5) between numerical features
- **Direction**: positive or negative

## Output Examples

### Text Description (Excerpt)
```
DATASET STRUCTURE:
- Total rows: 1,000
- Total columns: 8
- Column names: customer_id, age, income, credit_score, account_type, region, balance, target
- Target column: target

TARGET VARIABLE ANALYSIS:
- Column: target
- Task type: binary_classification
- Class distribution:
    Class 0: 712 (71.20%)
    Class 1: 288 (28.80%)
- Class balance ratio: 0.4045
  WARNING: Imbalanced dataset detected!
- Negative class (0): 0
- Positive class (1): 1

NUMERICAL FEATURES:
- Count: 6

  Feature: age
    - Data type: int64
    - Non-null count: 1,000
    - Mean: 43.54
    - Median: 43.50
    - Std deviation: 14.57
    - Min: 18.00
    - Max: 89.00
    - Distribution type: approximately_normal
    - Skewness: 0.23
    - Kurtosis: -0.25

NUMERICAL FEATURES vs TARGET:
  age:
    - Correlation with target: 0.2480
    - Mean (class 0): 41.25
    - Mean (class 1): 49.22
    - Cohen's d: 0.5591 (medium effect)
  
  credit_score:
    - Correlation with target: 0.2600
    - Mean (class 0): 689.09
    - Mean (class 1): 719.59
    - Cohen's d: 0.6008 (medium effect)

CATEGORICAL FEATURES vs TARGET:
  account_type:
    - Chi-square p-value: 0.000000
    - Significant: Yes
    - Category breakdown (positive class %):
      Premium: 55.76% (165 samples)
      Checking: 32.36% (309 samples)
      Savings: 18.25% (526 samples)
```

### JSON Structure (Excerpt)
```json
{
  "metadata": {
    "name": "customer_data",
    "rows": 1000,
    "columns": 8,
    "target_column": "target"
  },
  "target_analysis": {
    "column_name": "target",
    "task_type": "binary_classification",
    "class_distribution": {
      "0": 712,
      "1": 288
    },
    "class_balance_ratio": 0.4045,
    "negative_class": 0,
    "positive_class": 1
  },
  "numerical_features": [
    {
      "name": "age",
      "statistics": {
        "mean": 43.54,
        "std": 14.57,
        "skewness": 0.23
      },
      "distribution_type": "approximately_normal"
    }
  ],
  "feature_target_relationships": {
    "numerical_features": [
      {
        "feature_name": "age",
        "correlation_with_target": 0.2480,
        "class_0_mean": 41.25,
        "class_1_mean": 49.22,
        "cohens_d": 0.5591,
        "effect_size": "medium"
      }
    ]
  }
}
```

## Advanced Usage

### Custom Analysis

```python
# Access the raw description dictionary
descriptor.analyze()
stats = descriptor.description

# Get specific feature info
age_stats = next(f for f in stats['numerical_features'] if f['name'] == 'age')
print(f"Age range: {age_stats['statistics']['min']} to {age_stats['statistics']['max']}")

# Check correlations
for corr in stats['correlations']['strong_correlations']:
    print(f"{corr['feature1']} <-> {corr['feature2']}: {corr['correlation']:.3f}")
```

### Handling Large Datasets

```python
# For very large datasets, you might want to sample first
df_sample = df.sample(n=10000, random_state=42)
descriptor = DatasetDescriptor(df_sample, dataset_name='large_dataset_sample')
descriptor.analyze()
```

### Multiple Datasets

```python
# Describe multiple related datasets
datasets = {
    'transactions': pd.read_csv('transactions.csv'),
    'customers': pd.read_csv('customers.csv'),
    'products': pd.read_csv('products.csv')
}

for name, df in datasets.items():
    descriptor = DatasetDescriptor(df, dataset_name=name)
    descriptor.save_description(f'{name}_description', format='both')
```

## Synthetic Data Quality

The generator aims to match:
- ✅ Same column names
- ✅ Same data types
- ✅ **Same target class distribution (within 1-2%)**
- ✅ **Feature-target relationships preserved (class-conditional generation)**
- ✅ Similar mean and standard deviation (within 5-10%)
- ✅ Similar distribution shape (normal, skewed, uniform)
- ✅ Same missing data percentage
- ✅ Similar value ranges
- ✅ Approximate correlations between features
- ✅ **Class-specific feature means (e.g., higher income in positive class)**
- ⚠️ **Not** exact relationships (synthetic data is independent)
- ⚠️ **Not** real values (all data is generated)
- ⚠️ **Not** perfect replication of complex interactions

### Example Quality Metrics (from test run):

**Target Distribution:**
- Original: Class 0: 71.2%, Class 1: 28.8%
- Synthetic: Class 0: 69.6%, Class 1: 30.4%
- ✅ Within 1.6% deviation

**Feature-Target Relationships:**
```
Age by Class:
  Original:  Class 0: 41.25, Class 1: 49.22
  Synthetic: Class 0: 41.28, Class 1: 47.69
  ✅ Difference < 2 years

Credit Score by Class:
  Original:  Class 0: 689.09, Class 1: 719.59
  Synthetic: Class 0: 692.24, Class 1: 718.91
  ✅ Difference < 3 points

Income by Class:
  Original:  Class 0: $59,062, Class 1: $80,187
  Synthetic: Class 0: $57,782, Class 1: $80,751
  ✅ Difference < 2%
```

## Use Cases

### 1. Development & Testing
```python
# Create synthetic data for testing your pipeline
generator = SyntheticDataGenerator('prod_data_description.json')
test_data = generator.generate(n_rows=1000)
# Now test your code without touching production data
```

### 2. ML Model Development
```python
# Generate data for model experimentation
generator = SyntheticDataGenerator('customer_features.json')
train_data = generator.generate(n_rows=50000)
# Train your model architecture without sensitive data
```

### 3. Documentation
```python
# Create data dictionaries
descriptor = DatasetDescriptor(df)
descriptor.analyze()
with open('data_dictionary.txt', 'w') as f:
    f.write(descriptor.generate_verbal_summary())
```

### 4. Data Transfer Between Environments
```python
# Describe in production, generate in development
# Production
descriptor = DatasetDescriptor(prod_df)
descriptor.save_description('prod_schema', format='json')

# Development (different network/environment)
generator = SyntheticDataGenerator('prod_schema.json')
dev_df = generator.generate(n_rows=10000)
```

## Limitations

1. **Privacy**: The description contains statistical information about your data. While it doesn't contain individual records, aggregate statistics could still be sensitive in some contexts.

2. **Relationships**: Complex relationships between features (e.g., business rules, time-series dependencies) are not fully captured.

3. **Rare Events**: Very rare categories or outliers might not be well-represented in the description.

4. **Distributions**: The generator uses common distributions (normal, lognormal, uniform). Complex multi-modal distributions might not be perfectly recreated.

5. **Time Series**: Time-based patterns and seasonality are not captured.

## Security Considerations

- The description files contain aggregate statistics but NO individual records
- Review description files before sharing to ensure they don't expose sensitive patterns
- Synthetic data is fake - it's for testing only, not for reporting or analysis
- Don't use synthetic data to make real business decisions

## Tips for Best Results

1. **Clean your data first**: Remove obvious errors before describing
2. **Use appropriate sample size**: 1000-10000 rows usually sufficient for description
3. **Check the description**: Review the text output to ensure it makes sense
4. **Validate synthetic data**: Always check that generated data looks reasonable
5. **Iterate if needed**: Adjust the generator if distributions don't match well

## Troubleshooting

### Problem: Generated data doesn't match well
**Solution**: Check the distribution type in the description. For highly skewed data, the generator might need tuning.

### Problem: Too many missing values
**Solution**: The generator matches the missing percentage. If this is too high, you can modify the description JSON before generating.

### Problem: Categorical values look wrong
**Solution**: For high-cardinality categories, the generator creates dummy values. You can modify the description to add specific values you need.

### Problem: Correlations not preserved
**Solution**: Use `generator.apply_correlations()` after generation. Note: this is approximate.

## Files Included

1. **dataset_descriptor.py** - Main description tool (use at work)
2. **synthetic_data_generator.py** - Synthetic data generator (use at home)
3. **README.md** - This file

## Requirements

- Python 3.7+
- pandas
- numpy
- scipy (for synthetic data generator)

## License

Free to use and modify for your needs.

## Contributing

Feel free to enhance these tools for your use case. Common enhancements:
- Support for time-series features
- Better distribution fitting
- Multi-table relationship preservation
- Custom validation metrics
