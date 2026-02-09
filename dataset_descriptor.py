"""
Dataset Descriptor Tool
Generates comprehensive verbal descriptions of datasets for synthetic data recreation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any
import json
from datetime import datetime
from scipy.stats import chi2_contingency


class DatasetDescriptor:
    """Analyzes and describes datasets in detail"""
    
    def __init__(self, df: pd.DataFrame, dataset_name: str = "dataset"):
        self.df = df
        self.dataset_name = dataset_name
        self.description = {}
        
    def analyze(self, target_column: str = None) -> Dict[str, Any]:
        """
        Perform complete analysis of the dataset
        
        Args:
            target_column: Name of the target variable (for classification/regression tasks)
        """
        self.target_column = target_column
        
        # Auto-detect target column if not specified
        if self.target_column is None:
            if 'target' in self.df.columns:
                self.target_column = 'target'
        
        self.description = {
            "metadata": self._get_metadata(),
            "target_analysis": self._analyze_target() if self.target_column else None,
            "numerical_features": self._analyze_numerical(),
            "categorical_features": self._analyze_categorical(),
            "datetime_features": self._analyze_datetime(),
            "missing_data": self._analyze_missing(),
            "correlations": self._analyze_correlations(),
            "feature_target_relationships": self._analyze_feature_target_relationships() if self.target_column else None,
            "outliers": self._detect_outliers()
        }
        return self.description
    
    def _get_metadata(self) -> Dict[str, Any]:
        """Get basic metadata about the dataset"""
        metadata = {
            "name": self.dataset_name,
            "rows": len(self.df),
            "columns": len(self.df.columns),
            "column_names": list(self.df.columns),
            "memory_usage_mb": self.df.memory_usage(deep=True).sum() / 1024**2,
            "analysis_timestamp": datetime.now().isoformat()
        }
        
        if hasattr(self, 'target_column') and self.target_column:
            metadata["target_column"] = self.target_column
        
        return metadata
    
    def _analyze_target(self) -> Dict[str, Any]:
        """Analyze the target variable for ML tasks"""
        if self.target_column not in self.df.columns:
            return {"error": f"Target column '{self.target_column}' not found in dataset"}
        
        target = self.df[self.target_column]
        target_info = {
            "column_name": self.target_column,
            "dtype": str(target.dtype),
            "missing_count": int(target.isna().sum()),
            "missing_percentage": float((target.isna().sum() / len(self.df)) * 100)
        }
        
        # Determine if binary classification, multiclass, or regression
        unique_values = target.dropna().nunique()
        
        if pd.api.types.is_numeric_dtype(target):
            if unique_values == 2:
                # Binary classification
                target_info["task_type"] = "binary_classification"
                value_counts = target.value_counts()
                target_info["class_distribution"] = {
                    str(k): int(v) for k, v in value_counts.items()
                }
                target_info["class_percentages"] = {
                    str(k): float((v / len(target.dropna())) * 100) 
                    for k, v in value_counts.items()
                }
                target_info["class_balance_ratio"] = float(
                    min(value_counts.values) / max(value_counts.values)
                )
                # Get the positive and negative class
                classes = sorted(target.dropna().unique())
                target_info["negative_class"] = int(classes[0]) if len(classes) > 0 else None
                target_info["positive_class"] = int(classes[1]) if len(classes) > 1 else None
                
            elif unique_values <= 20:
                # Multiclass classification
                target_info["task_type"] = "multiclass_classification"
                value_counts = target.value_counts()
                target_info["num_classes"] = int(unique_values)
                target_info["class_distribution"] = {
                    str(k): int(v) for k, v in value_counts.items()
                }
                target_info["class_percentages"] = {
                    str(k): float((v / len(target.dropna())) * 100) 
                    for k, v in value_counts.items()
                }
            else:
                # Regression
                target_info["task_type"] = "regression"
                target_clean = target.dropna()
                target_info["statistics"] = {
                    "mean": float(target_clean.mean()),
                    "median": float(target_clean.median()),
                    "std": float(target_clean.std()),
                    "min": float(target_clean.min()),
                    "max": float(target_clean.max()),
                    "q1": float(target_clean.quantile(0.25)),
                    "q3": float(target_clean.quantile(0.75))
                }
        else:
            # Categorical target
            value_counts = target.value_counts()
            if unique_values == 2:
                target_info["task_type"] = "binary_classification"
                target_info["class_distribution"] = {
                    str(k): int(v) for k, v in value_counts.items()
                }
                target_info["class_percentages"] = {
                    str(k): float((v / len(target.dropna())) * 100) 
                    for k, v in value_counts.items()
                }
                target_info["class_balance_ratio"] = float(
                    min(value_counts.values) / max(value_counts.values)
                )
                classes = list(value_counts.index)
                target_info["negative_class"] = str(classes[1]) if len(classes) > 1 else None
                target_info["positive_class"] = str(classes[0]) if len(classes) > 0 else None
            else:
                target_info["task_type"] = "multiclass_classification"
                target_info["num_classes"] = int(unique_values)
                target_info["class_distribution"] = {
                    str(k): int(v) for k, v in value_counts.items()
                }
                target_info["class_percentages"] = {
                    str(k): float((v / len(target.dropna())) * 100) 
                    for k, v in value_counts.items()
                }
        
        return target_info
    
    def _get_metadata(self) -> Dict[str, Any]:
        """Get basic metadata about the dataset"""
        metadata = {
            "name": self.dataset_name,
            "rows": len(self.df),
            "columns": len(self.df.columns),
            "column_names": list(self.df.columns),
            "memory_usage_mb": self.df.memory_usage(deep=True).sum() / 1024**2,
            "analysis_timestamp": datetime.now().isoformat()
        }
        
        if hasattr(self, 'target_column') and self.target_column:
            metadata["target_column"] = self.target_column
        
        return metadata
    
    def _analyze_numerical(self) -> List[Dict[str, Any]]:
        """Analyze numerical features in detail"""
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        features = []
        
        for col in numerical_cols:
            data = self.df[col].dropna()
            if len(data) == 0:
                continue
                
            feature_info = {
                "name": col,
                "dtype": str(self.df[col].dtype),
                "count": len(data),
                "missing_count": self.df[col].isna().sum(),
                "missing_percentage": (self.df[col].isna().sum() / len(self.df)) * 100,
                "statistics": {
                    "mean": float(data.mean()),
                    "median": float(data.median()),
                    "std": float(data.std()),
                    "min": float(data.min()),
                    "max": float(data.max()),
                    "q1": float(data.quantile(0.25)),
                    "q3": float(data.quantile(0.75)),
                    "iqr": float(data.quantile(0.75) - data.quantile(0.25)),
                    "skewness": float(data.skew()),
                    "kurtosis": float(data.kurtosis())
                },
                "percentiles": {
                    "p5": float(data.quantile(0.05)),
                    "p10": float(data.quantile(0.10)),
                    "p25": float(data.quantile(0.25)),
                    "p50": float(data.quantile(0.50)),
                    "p75": float(data.quantile(0.75)),
                    "p90": float(data.quantile(0.90)),
                    "p95": float(data.quantile(0.95)),
                    "p99": float(data.quantile(0.99))
                },
                "unique_values": int(data.nunique()),
                "distribution_type": self._infer_distribution_type(data)
            }
            
            # Check if it's integer-like
            if np.allclose(data, data.astype(int), rtol=0):
                feature_info["is_integer_valued"] = True
            
            features.append(feature_info)
        
        return features
    
    def _infer_distribution_type(self, data: pd.Series) -> str:
        """Infer the likely distribution type"""
        skewness = data.skew()
        kurtosis = data.kurtosis()
        
        # Check if approximately uniform
        if abs(kurtosis + 1.2) < 0.5:
            return "approximately_uniform"
        # Check if approximately normal
        elif abs(skewness) < 0.5 and abs(kurtosis) < 1:
            return "approximately_normal"
        # Check if right-skewed
        elif skewness > 1:
            return "right_skewed_possibly_exponential_or_lognormal"
        # Check if left-skewed
        elif skewness < -1:
            return "left_skewed"
        else:
            return "mixed_or_complex"
    
    def _analyze_categorical(self) -> List[Dict[str, Any]]:
        """Analyze categorical features"""
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns
        features = []
        
        for col in categorical_cols:
            data = self.df[col].dropna()
            value_counts = self.df[col].value_counts()
            
            feature_info = {
                "name": col,
                "dtype": str(self.df[col].dtype),
                "count": len(data),
                "missing_count": self.df[col].isna().sum(),
                "missing_percentage": (self.df[col].isna().sum() / len(self.df)) * 100,
                "unique_values": int(data.nunique()),
                "cardinality": "high" if data.nunique() > 50 else "medium" if data.nunique() > 10 else "low",
                "top_10_values": {
                    str(k): int(v) for k, v in value_counts.head(10).items()
                },
                "top_10_percentages": {
                    str(k): float((v / len(self.df)) * 100) 
                    for k, v in value_counts.head(10).items()
                },
                "entropy": float(-sum((value_counts / len(data)) * np.log2(value_counts / len(data)))),
                "mode": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                "mode_frequency": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0
            }
            
            # Sample values for very high cardinality
            if data.nunique() > 100:
                feature_info["sample_values"] = list(data.sample(min(20, len(data))).astype(str))
            
            features.append(feature_info)
        
        return features
    
    def _analyze_datetime(self) -> List[Dict[str, Any]]:
        """Analyze datetime features"""
        datetime_cols = self.df.select_dtypes(include=['datetime64']).columns
        features = []
        
        for col in datetime_cols:
            data = self.df[col].dropna()
            if len(data) == 0:
                continue
            
            feature_info = {
                "name": col,
                "dtype": str(self.df[col].dtype),
                "count": len(data),
                "missing_count": self.df[col].isna().sum(),
                "missing_percentage": (self.df[col].isna().sum() / len(self.df)) * 100,
                "min_date": str(data.min()),
                "max_date": str(data.max()),
                "range_days": (data.max() - data.min()).days,
                "unique_values": int(data.nunique())
            }
            
            features.append(feature_info)
        
        return features
    
    def _analyze_missing(self) -> Dict[str, Any]:
        """Analyze missing data patterns"""
        missing_counts = self.df.isna().sum()
        missing_cols = missing_counts[missing_counts > 0]
        
        return {
            "total_missing_values": int(self.df.isna().sum().sum()),
            "columns_with_missing": {
                col: {
                    "count": int(count),
                    "percentage": float((count / len(self.df)) * 100)
                }
                for col, count in missing_cols.items()
            },
            "rows_with_any_missing": int(self.df.isna().any(axis=1).sum()),
            "complete_rows": int((~self.df.isna().any(axis=1)).sum())
        }
    
    def _analyze_correlations(self) -> Dict[str, Any]:
        """Analyze correlations between numerical features"""
        numerical_df = self.df.select_dtypes(include=[np.number])
        
        if len(numerical_df.columns) < 2:
            return {"message": "Insufficient numerical columns for correlation analysis"}
        
        corr_matrix = numerical_df.corr()
        
        # Find strong correlations (excluding diagonal)
        strong_correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.5:  # Threshold for "strong"
                    strong_correlations.append({
                        "feature1": corr_matrix.columns[i],
                        "feature2": corr_matrix.columns[j],
                        "correlation": float(corr_value),
                        "strength": "strong" if abs(corr_value) > 0.7 else "moderate"
                    })
        
        return {
            "correlation_matrix_shape": list(corr_matrix.shape),
            "strong_correlations": strong_correlations,
            "num_strong_correlations": len(strong_correlations)
        }
    
    def _analyze_feature_target_relationships(self) -> Dict[str, Any]:
        """Analyze relationships between features and target variable"""
        if not self.target_column or self.target_column not in self.df.columns:
            return {}
        
        target = self.df[self.target_column]
        relationships = {
            "numerical_features": [],
            "categorical_features": []
        }
        
        # For binary classification target
        if target.nunique() == 2:
            target_binary = target.dropna()
            
            # Numerical feature relationships
            numerical_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if col == self.target_column:
                    continue
                
                feature_data = self.df[col].dropna()
                if len(feature_data) == 0:
                    continue
                
                # Calculate correlation with target
                valid_indices = target.notna() & self.df[col].notna()
                if valid_indices.sum() < 10:
                    continue
                
                correlation = target[valid_indices].corr(self.df[col][valid_indices])
                
                # Calculate mean/median by class
                class_0_data = self.df[self.df[self.target_column] == target.min()][col].dropna()
                class_1_data = self.df[self.df[self.target_column] == target.max()][col].dropna()
                
                feature_info = {
                    "feature_name": col,
                    "correlation_with_target": float(correlation) if not np.isnan(correlation) else None,
                    "class_0_mean": float(class_0_data.mean()) if len(class_0_data) > 0 else None,
                    "class_1_mean": float(class_1_data.mean()) if len(class_1_data) > 0 else None,
                    "class_0_median": float(class_0_data.median()) if len(class_0_data) > 0 else None,
                    "class_1_median": float(class_1_data.median()) if len(class_1_data) > 0 else None,
                    "class_0_std": float(class_0_data.std()) if len(class_0_data) > 0 else None,
                    "class_1_std": float(class_1_data.std()) if len(class_1_data) > 0 else None
                }
                
                # Calculate effect size (Cohen's d)
                if len(class_0_data) > 0 and len(class_1_data) > 0:
                    pooled_std = np.sqrt((class_0_data.var() + class_1_data.var()) / 2)
                    if pooled_std > 0:
                        cohens_d = (class_1_data.mean() - class_0_data.mean()) / pooled_std
                        feature_info["cohens_d"] = float(cohens_d)
                        feature_info["effect_size"] = "large" if abs(cohens_d) > 0.8 else "medium" if abs(cohens_d) > 0.5 else "small"
                
                relationships["numerical_features"].append(feature_info)
            
            # Categorical feature relationships
            categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns
            for col in categorical_cols:
                if col == self.target_column:
                    continue
                
                # Calculate class distribution by category
                contingency = pd.crosstab(self.df[col], target)
                if len(contingency) == 0:
                    continue
                
                # Calculate percentage of positive class for each category
                category_info = {}
                for category in contingency.index:
                    total = contingency.loc[category].sum()
                    if total > 0:
                        positive_pct = (contingency.loc[category].iloc[-1] / total) * 100
                        category_info[str(category)] = {
                            "count": int(total),
                            "positive_class_percentage": float(positive_pct)
                        }
                
                # Calculate chi-square test statistic
                from scipy.stats import chi2_contingency
                chi2, p_value, dof, expected = chi2_contingency(contingency)
                
                feature_info = {
                    "feature_name": col,
                    "category_target_distribution": category_info,
                    "chi_square_statistic": float(chi2),
                    "chi_square_p_value": float(p_value),
                    "is_significant": bool(p_value < 0.05)
                }
                
                relationships["categorical_features"].append(feature_info)
        
        return relationships
    
    def _detect_outliers(self) -> Dict[str, Any]:
        """Detect outliers using IQR method"""
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        outlier_info = {}
        
        for col in numerical_cols:
            data = self.df[col].dropna()
            if len(data) == 0:
                continue
            
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = data[(data < lower_bound) | (data > upper_bound)]
            
            if len(outliers) > 0:
                outlier_info[col] = {
                    "count": len(outliers),
                    "percentage": float((len(outliers) / len(data)) * 100),
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound)
                }
        
        return outlier_info
    
    def _json_converter(self, obj):
        """Convert numpy types to Python native types for JSON serialization"""
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    def generate_verbal_summary(self) -> str:
        """Generate a comprehensive verbal summary"""
        if not self.description:
            self.analyze()
        
        summary_lines = []
        
        # Header
        summary_lines.append(f"=" * 80)
        summary_lines.append(f"DATASET DESCRIPTION: {self.description['metadata']['name']}")
        summary_lines.append(f"Generated: {self.description['metadata']['analysis_timestamp']}")
        summary_lines.append(f"=" * 80)
        summary_lines.append("")
        
        # Overall Structure
        summary_lines.append("DATASET STRUCTURE:")
        summary_lines.append(f"- Total rows: {self.description['metadata']['rows']:,}")
        summary_lines.append(f"- Total columns: {self.description['metadata']['columns']}")
        summary_lines.append(f"- Column names: {', '.join(self.description['metadata']['column_names'])}")
        if 'target_column' in self.description['metadata']:
            summary_lines.append(f"- Target column: {self.description['metadata']['target_column']}")
        summary_lines.append("")
        
        # Target Analysis
        if self.description.get('target_analysis'):
            target = self.description['target_analysis']
            summary_lines.append("TARGET VARIABLE ANALYSIS:")
            summary_lines.append(f"- Column: {target['column_name']}")
            summary_lines.append(f"- Task type: {target['task_type']}")
            
            if target['missing_count'] > 0:
                summary_lines.append(f"- Missing values: {target['missing_count']:,} ({target['missing_percentage']:.2f}%)")
            
            if target['task_type'] in ['binary_classification', 'multiclass_classification']:
                summary_lines.append(f"- Class distribution:")
                for cls, count in target['class_distribution'].items():
                    pct = target['class_percentages'][cls]
                    summary_lines.append(f"    Class {cls}: {count:,} ({pct:.2f}%)")
                
                if 'class_balance_ratio' in target:
                    summary_lines.append(f"- Class balance ratio: {target['class_balance_ratio']:.4f}")
                    if target['class_balance_ratio'] < 0.5:
                        summary_lines.append(f"  WARNING: Imbalanced dataset detected!")
                
                if target['task_type'] == 'binary_classification':
                    summary_lines.append(f"- Negative class (0): {target['negative_class']}")
                    summary_lines.append(f"- Positive class (1): {target['positive_class']}")
            
            elif target['task_type'] == 'regression':
                stats = target['statistics']
                summary_lines.append(f"- Mean: {stats['mean']:.4f}")
                summary_lines.append(f"- Median: {stats['median']:.4f}")
                summary_lines.append(f"- Std: {stats['std']:.4f}")
                summary_lines.append(f"- Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
            
            summary_lines.append("")
        
        # Numerical Features
        if self.description['numerical_features']:
            summary_lines.append("NUMERICAL FEATURES:")
            summary_lines.append(f"- Count: {len(self.description['numerical_features'])}")
            summary_lines.append("")
            
            for feat in self.description['numerical_features']:
                summary_lines.append(f"  Feature: {feat['name']}")
                summary_lines.append(f"    - Data type: {feat['dtype']}")
                summary_lines.append(f"    - Non-null count: {feat['count']:,}")
                if feat['missing_count'] > 0:
                    summary_lines.append(f"    - Missing values: {feat['missing_count']:,} ({feat['missing_percentage']:.2f}%)")
                summary_lines.append(f"    - Unique values: {feat['unique_values']:,}")
                
                stats = feat['statistics']
                summary_lines.append(f"    - Mean: {stats['mean']:.4f}")
                summary_lines.append(f"    - Median: {stats['median']:.4f}")
                summary_lines.append(f"    - Std deviation: {stats['std']:.4f}")
                summary_lines.append(f"    - Min: {stats['min']:.4f}")
                summary_lines.append(f"    - Max: {stats['max']:.4f}")
                summary_lines.append(f"    - Q1 (25%): {stats['q1']:.4f}")
                summary_lines.append(f"    - Q3 (75%): {stats['q3']:.4f}")
                summary_lines.append(f"    - IQR: {stats['iqr']:.4f}")
                summary_lines.append(f"    - Skewness: {stats['skewness']:.4f}")
                summary_lines.append(f"    - Kurtosis: {stats['kurtosis']:.4f}")
                summary_lines.append(f"    - Distribution type: {feat['distribution_type']}")
                
                if feat.get('is_integer_valued'):
                    summary_lines.append(f"    - Note: Values are integer-like (should be generated as integers)")
                
                summary_lines.append(f"    - Percentiles:")
                for p, v in feat['percentiles'].items():
                    summary_lines.append(f"      {p}: {v:.4f}")
                summary_lines.append("")
        
        # Categorical Features
        if self.description['categorical_features']:
            summary_lines.append("CATEGORICAL FEATURES:")
            summary_lines.append(f"- Count: {len(self.description['categorical_features'])}")
            summary_lines.append("")
            
            for feat in self.description['categorical_features']:
                summary_lines.append(f"  Feature: {feat['name']}")
                summary_lines.append(f"    - Data type: {feat['dtype']}")
                summary_lines.append(f"    - Non-null count: {feat['count']:,}")
                if feat['missing_count'] > 0:
                    summary_lines.append(f"    - Missing values: {feat['missing_count']:,} ({feat['missing_percentage']:.2f}%)")
                summary_lines.append(f"    - Unique values: {feat['unique_values']:,}")
                summary_lines.append(f"    - Cardinality: {feat['cardinality']}")
                summary_lines.append(f"    - Mode: {feat['mode']} (appears {feat['mode_frequency']:,} times)")
                summary_lines.append(f"    - Entropy: {feat['entropy']:.4f}")
                summary_lines.append(f"    - Top 10 values with frequencies:")
                
                for val, pct in feat['top_10_percentages'].items():
                    count = feat['top_10_values'][val]
                    summary_lines.append(f"      '{val}': {count:,} occurrences ({pct:.2f}%)")
                
                if 'sample_values' in feat:
                    summary_lines.append(f"    - Sample values (high cardinality): {', '.join(feat['sample_values'][:10])}")
                summary_lines.append("")
        
        # Datetime Features
        if self.description['datetime_features']:
            summary_lines.append("DATETIME FEATURES:")
            summary_lines.append(f"- Count: {len(self.description['datetime_features'])}")
            summary_lines.append("")
            
            for feat in self.description['datetime_features']:
                summary_lines.append(f"  Feature: {feat['name']}")
                summary_lines.append(f"    - Non-null count: {feat['count']:,}")
                if feat['missing_count'] > 0:
                    summary_lines.append(f"    - Missing values: {feat['missing_count']:,} ({feat['missing_percentage']:.2f}%)")
                summary_lines.append(f"    - Date range: {feat['min_date']} to {feat['max_date']}")
                summary_lines.append(f"    - Range in days: {feat['range_days']:,}")
                summary_lines.append(f"    - Unique values: {feat['unique_values']:,}")
                summary_lines.append("")
        
        # Missing Data Summary
        if self.description['missing_data']['total_missing_values'] > 0:
            summary_lines.append("MISSING DATA SUMMARY:")
            summary_lines.append(f"- Total missing values: {self.description['missing_data']['total_missing_values']:,}")
            summary_lines.append(f"- Rows with any missing: {self.description['missing_data']['rows_with_any_missing']:,}")
            summary_lines.append(f"- Complete rows: {self.description['missing_data']['complete_rows']:,}")
            summary_lines.append("- Columns with missing data:")
            for col, info in self.description['missing_data']['columns_with_missing'].items():
                summary_lines.append(f"    {col}: {info['count']:,} ({info['percentage']:.2f}%)")
            summary_lines.append("")
        
        # Correlations
        if 'strong_correlations' in self.description['correlations']:
            if self.description['correlations']['strong_correlations']:
                summary_lines.append("STRONG CORRELATIONS (|r| > 0.5):")
                for corr in self.description['correlations']['strong_correlations']:
                    summary_lines.append(
                        f"  {corr['feature1']} <-> {corr['feature2']}: "
                        f"{corr['correlation']:.4f} ({corr['strength']})"
                    )
                summary_lines.append("")
        
        # Feature-Target Relationships
        if self.description.get('feature_target_relationships'):
            rel = self.description['feature_target_relationships']
            
            if rel.get('numerical_features'):
                summary_lines.append("NUMERICAL FEATURES vs TARGET:")
                for feat in sorted(rel['numerical_features'], 
                                 key=lambda x: abs(x.get('correlation_with_target', 0)), 
                                 reverse=True)[:10]:  # Top 10 most correlated
                    summary_lines.append(f"  {feat['feature_name']}:")
                    if feat.get('correlation_with_target') is not None:
                        summary_lines.append(f"    - Correlation with target: {feat['correlation_with_target']:.4f}")
                    if feat.get('class_0_mean') is not None and feat.get('class_1_mean') is not None:
                        summary_lines.append(f"    - Mean (class 0): {feat['class_0_mean']:.4f}")
                        summary_lines.append(f"    - Mean (class 1): {feat['class_1_mean']:.4f}")
                    if feat.get('cohens_d') is not None:
                        summary_lines.append(f"    - Cohen's d: {feat['cohens_d']:.4f} ({feat['effect_size']} effect)")
                summary_lines.append("")
            
            if rel.get('categorical_features'):
                summary_lines.append("CATEGORICAL FEATURES vs TARGET:")
                for feat in sorted(rel['categorical_features'], 
                                 key=lambda x: x.get('chi_square_p_value', 1))[:10]:  # Top 10 most significant
                    summary_lines.append(f"  {feat['feature_name']}:")
                    summary_lines.append(f"    - Chi-square p-value: {feat['chi_square_p_value']:.6f}")
                    summary_lines.append(f"    - Significant: {'Yes' if feat['is_significant'] else 'No'}")
                    summary_lines.append(f"    - Category breakdown (positive class %):")
                    for cat, info in list(feat['category_target_distribution'].items())[:5]:
                        summary_lines.append(f"      {cat}: {info['positive_class_percentage']:.2f}% ({info['count']} samples)")
                summary_lines.append("")
        
        # Outliers
        if self.description['outliers']:
            summary_lines.append("OUTLIERS (IQR method):")
            for col, info in self.description['outliers'].items():
                summary_lines.append(
                    f"  {col}: {info['count']} outliers ({info['percentage']:.2f}%), "
                    f"bounds: [{info['lower_bound']:.4f}, {info['upper_bound']:.4f}]"
                )
            summary_lines.append("")
        
        summary_lines.append("=" * 80)
        summary_lines.append("END OF DESCRIPTION")
        summary_lines.append("=" * 80)
        
        return "\n".join(summary_lines)
    
    def save_description(self, output_path: str, format: str = 'both'):
        """
        Save the description to file(s)
        
        Args:
            output_path: Base path for output files (without extension)
            format: 'json', 'text', or 'both'
        """
        if not self.description:
            self.analyze()
        
        if format in ['json', 'both']:
            json_path = f"{output_path}.json"
            with open(json_path, 'w') as f:
                json.dump(self.description, f, indent=2, default=self._json_converter)
            print(f"Saved JSON description to: {json_path}")
        
        if format in ['text', 'both']:
            text_path = f"{output_path}.txt"
            with open(text_path, 'w') as f:
                f.write(self.generate_verbal_summary())
            print(f"Saved text description to: {text_path}")


def main():
    """Example usage"""
    # Example with a simple dataset
    print("Creating example dataset...")
    
    # Create sample data
    np.random.seed(42)
    
    # First create target variable (binary classification)
    target = np.random.choice([0, 1], 1000, p=[0.7, 0.3])  # Imbalanced classes
    
    # Create features that correlate with target
    sample_data = {
        'customer_id': range(1, 1001),
        # Age: slightly higher for positive class
        'age': np.where(
            target == 1,
            np.random.normal(50, 15, 1000).clip(18, 90).astype(int),
            np.random.normal(42, 15, 1000).clip(18, 90).astype(int)
        ),
        # Income: higher for positive class (right-skewed)
        'income': np.where(
            target == 1,
            np.random.lognormal(11.2, 0.5, 1000),
            np.random.lognormal(10.9, 0.5, 1000)
        ),
        # Credit score: higher for positive class
        'credit_score': np.where(
            target == 1,
            np.random.normal(720, 50, 1000).clip(300, 850).astype(int),
            np.random.normal(690, 50, 1000).clip(300, 850).astype(int)
        ),
        # Account type: more Premium in positive class
        'account_type': np.where(
            target == 1,
            np.random.choice(['Savings', 'Checking', 'Premium'], 1000, p=[0.3, 0.3, 0.4]),
            np.random.choice(['Savings', 'Checking', 'Premium'], 1000, p=[0.6, 0.3, 0.1])
        ),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 1000),
        'balance': np.random.exponential(5000, 1000),
        'target': target  # Binary target for classification
    }
    
    df = pd.DataFrame(sample_data)
    
    # Add some missing values
    df.loc[df.sample(frac=0.05).index, 'income'] = np.nan
    df.loc[df.sample(frac=0.02).index, 'credit_score'] = np.nan
    
    # Create descriptor with target column specified
    descriptor = DatasetDescriptor(df, dataset_name="bank_customers_example")
    
    # Generate and print summary (auto-detects 'target' column)
    print("\nAnalyzing dataset...")
    descriptor.analyze()  # Will auto-detect 'target' column
    
    print("\n" + descriptor.generate_verbal_summary())
    
    # Save outputs
    descriptor.save_description('/home/claude/dataset_description', format='both')
    
    print("\n" + "="*80)
    print("USAGE INSTRUCTIONS:")
    print("="*80)
    print("""
To use this tool with your own data:

1. Load your dataset:
   df = pd.read_csv('your_data.csv')  # or read_excel, etc.

2. Create descriptor:
   descriptor = DatasetDescriptor(df, dataset_name='your_dataset_name')

3. Generate description:
   descriptor.analyze()
   print(descriptor.generate_verbal_summary())

4. Save to files:
   descriptor.save_description('/path/to/output', format='both')
   
This will create:
- A JSON file with structured data (for programmatic use)
- A text file with human-readable description (for documentation)

Take the text description home and use it with AI tools to generate
synthetic data that matches your original dataset's properties!
    """)


if __name__ == "__main__":
    main()
