"""
Synthetic Data Generator
Uses dataset descriptions to generate synthetic data with matching properties
Run this on your home laptop with the description files from work
"""

import pandas as pd
import numpy as np
import json
from typing import Dict, Any, List
from scipy import stats


class SyntheticDataGenerator:
    """Generates synthetic data based on dataset descriptions"""
    
    def __init__(self, description_path: str):
        """
        Initialize with a JSON description file
        
        Args:
            description_path: Path to the .json description file
        """
        with open(description_path, 'r') as f:
            self.description = json.load(f)
        
        self.df = None
    
    def generate(self, n_rows: int = None, preserve_target_distribution: bool = True) -> pd.DataFrame:
        """
        Generate synthetic data matching the description
        
        Args:
            n_rows: Number of rows to generate (defaults to original dataset size)
            preserve_target_distribution: If True, generate target first and condition features on it
        """
        if n_rows is None:
            n_rows = self.description['metadata']['rows']
        
        data = {}
        
        # Check if there's a target variable
        target_column = self.description['metadata'].get('target_column')
        target_analysis = self.description.get('target_analysis')
        
        # Generate target first if it exists and we're preserving distribution
        if target_column and target_analysis and preserve_target_distribution:
            data[target_column] = self._generate_target(target_analysis, n_rows)
        
        # Generate numerical features
        for feat in self.description['numerical_features']:
            if feat['name'] == target_column:
                # Skip target if already generated
                if target_column in data:
                    continue
            
            # If target exists, generate conditionally
            if target_column and target_column in data and preserve_target_distribution:
                data[feat['name']] = self._generate_numerical_conditional(
                    feat, data[target_column], n_rows
                )
            else:
                data[feat['name']] = self._generate_numerical(feat, n_rows)
        
        # Generate categorical features
        for feat in self.description['categorical_features']:
            if feat['name'] == target_column:
                # Skip target if already generated
                if target_column in data:
                    continue
            
            # If target exists, generate conditionally
            if target_column and target_column in data and preserve_target_distribution:
                data[feat['name']] = self._generate_categorical_conditional(
                    feat, data[target_column], n_rows
                )
            else:
                data[feat['name']] = self._generate_categorical(feat, n_rows)
        
        # Generate datetime features
        for feat in self.description['datetime_features']:
            data[feat['name']] = self._generate_datetime(feat, n_rows)
        
        # Create DataFrame
        self.df = pd.DataFrame(data)
        
        # Apply missing values
        self._apply_missing_values()
        
        # Reorder columns to match original
        original_order = self.description['metadata']['column_names']
        self.df = self.df[original_order]
        
        return self.df
    
    def _generate_target(self, target_info: Dict[str, Any], n_rows: int) -> np.ndarray:
        """Generate the target variable based on its analysis"""
        task_type = target_info['task_type']
        
        if task_type == 'binary_classification':
            # Generate binary target with matching class distribution
            class_dist = target_info['class_distribution']
            classes = list(class_dist.keys())
            counts = list(class_dist.values())
            
            # Convert to probabilities
            total = sum(counts)
            probs = [c / total for c in counts]
            
            # Generate target
            if target_info['dtype'] in ['int64', 'int32', 'int']:
                # Numeric target
                target = np.random.choice(
                    [int(c) for c in classes],
                    size=n_rows,
                    p=probs
                )
            else:
                # Categorical target
                target = np.random.choice(classes, size=n_rows, p=probs)
            
            return target
        
        elif task_type == 'multiclass_classification':
            # Similar to binary but with more classes
            class_dist = target_info['class_distribution']
            classes = list(class_dist.keys())
            counts = list(class_dist.values())
            
            total = sum(counts)
            probs = [c / total for c in counts]
            
            target = np.random.choice(classes, size=n_rows, p=probs)
            return target
        
        elif task_type == 'regression':
            # Generate continuous target
            stats = target_info['statistics']
            target = np.random.normal(
                loc=stats['mean'],
                scale=stats['std'],
                size=n_rows
            )
            target = np.clip(target, stats['min'], stats['max'])
            return target
        
        else:
            # Fallback
            return np.zeros(n_rows)
    
    def _generate_numerical_conditional(self, feat: Dict[str, Any], target: np.ndarray, 
                                       n_rows: int) -> np.ndarray:
        """Generate numerical feature conditioned on target values"""
        # Check if we have feature-target relationship info
        relationships = self.description.get('feature_target_relationships', {})
        numerical_rels = relationships.get('numerical_features', [])
        
        # Find this feature's relationship with target
        feat_rel = None
        for rel in numerical_rels:
            if rel['feature_name'] == feat['name']:
                feat_rel = rel
                break
        
        if feat_rel and feat_rel.get('class_0_mean') is not None:
            # Generate using class-specific distributions
            unique_classes = np.unique(target)
            data = np.zeros(n_rows)
            
            for i, cls in enumerate(unique_classes):
                mask = target == cls
                n_class = mask.sum()
                
                if n_class == 0:
                    continue
                
                # Get class-specific parameters
                if i == 0:  # First class
                    mean = feat_rel['class_0_mean']
                    std = feat_rel.get('class_0_std', feat['statistics']['std'])
                elif i == 1:  # Second class
                    mean = feat_rel['class_1_mean']
                    std = feat_rel.get('class_1_std', feat['statistics']['std'])
                else:
                    # Fallback to overall statistics
                    mean = feat['statistics']['mean']
                    std = feat['statistics']['std']
                
                # Generate for this class
                class_data = np.random.normal(loc=mean, scale=std, size=n_class)
                class_data = np.clip(class_data, feat['statistics']['min'], 
                                   feat['statistics']['max'])
                
                if feat.get('is_integer_valued', False) or 'int' in feat['dtype'].lower():
                    class_data = np.round(class_data).astype(int)
                
                data[mask] = class_data
            
            return data
        else:
            # No relationship info, generate normally
            return self._generate_numerical(feat, n_rows)
    
    def _generate_categorical_conditional(self, feat: Dict[str, Any], target: np.ndarray,
                                         n_rows: int) -> np.ndarray:
        """Generate categorical feature conditioned on target values"""
        # Check if we have feature-target relationship info
        relationships = self.description.get('feature_target_relationships', {})
        categorical_rels = relationships.get('categorical_features', [])
        
        # Find this feature's relationship with target
        feat_rel = None
        for rel in categorical_rels:
            if rel['feature_name'] == feat['name']:
                feat_rel = rel
                break
        
        if feat_rel and feat_rel.get('category_target_distribution'):
            # We have category-specific target probabilities
            # For now, use the overall distribution (more complex conditioning would require inverse modeling)
            # TODO: Could implement more sophisticated conditional generation
            return self._generate_categorical(feat, n_rows)
        else:
            return self._generate_categorical(feat, n_rows)
    
    def _generate_numerical(self, feat: Dict[str, Any], n_rows: int) -> np.ndarray:
        """Generate numerical feature based on its description"""
        stats_info = feat['statistics']
        dist_type = feat['distribution_type']
        
        # Choose generation strategy based on distribution type
        if dist_type == 'approximately_normal':
            # Use normal distribution
            data = np.random.normal(
                loc=stats_info['mean'],
                scale=stats_info['std'],
                size=n_rows
            )
            # Clip to observed range
            data = np.clip(data, stats_info['min'], stats_info['max'])
        
        elif dist_type == 'approximately_uniform':
            # Use uniform distribution
            data = np.random.uniform(
                low=stats_info['min'],
                high=stats_info['max'],
                size=n_rows
            )
        
        elif 'lognormal' in dist_type or dist_type == 'right_skewed_possibly_exponential_or_lognormal':
            # Use lognormal for right-skewed data
            # Estimate parameters from mean and std
            if stats_info['mean'] > 0 and stats_info['std'] > 0:
                mu = np.log(stats_info['mean']**2 / np.sqrt(stats_info['std']**2 + stats_info['mean']**2))
                sigma = np.sqrt(np.log(1 + (stats_info['std']**2 / stats_info['mean']**2)))
                data = np.random.lognormal(mean=mu, sigma=sigma, size=n_rows)
                # Clip to observed range
                data = np.clip(data, stats_info['min'], stats_info['max'])
            else:
                # Fallback to normal
                data = np.random.normal(stats_info['mean'], stats_info['std'], n_rows)
                data = np.clip(data, stats_info['min'], stats_info['max'])
        
        else:
            # Default to normal distribution with clipping
            data = np.random.normal(
                loc=stats_info['mean'],
                scale=stats_info['std'],
                size=n_rows
            )
            data = np.clip(data, stats_info['min'], stats_info['max'])
        
        # Convert to integers if needed
        if feat.get('is_integer_valued', False) or 'int' in feat['dtype'].lower():
            data = np.round(data).astype(int)
        
        return data
    
    def _generate_categorical(self, feat: Dict[str, Any], n_rows: int) -> np.ndarray:
        """Generate categorical feature based on its description"""
        # Get top values and their percentages
        top_values = feat['top_10_values']
        top_percentages = feat['top_10_percentages']
        
        # Normalize percentages to probabilities
        values = list(top_values.keys())
        probabilities = [top_percentages[v] / 100 for v in values]
        
        # If probabilities don't sum to 1, there are other values
        remaining_prob = 1.0 - sum(probabilities)
        
        if remaining_prob > 0.01 and feat['unique_values'] > len(values):
            # There are more categories not in top 10
            # Generate some additional dummy categories
            n_additional = min(feat['unique_values'] - len(values), 20)
            for i in range(n_additional):
                values.append(f"other_category_{i+1}")
            
            # Distribute remaining probability evenly
            additional_prob = remaining_prob / n_additional
            probabilities.extend([additional_prob] * n_additional)
        
        # Normalize probabilities to sum to 1
        probabilities = np.array(probabilities)
        probabilities = probabilities / probabilities.sum()
        
        # Generate data
        data = np.random.choice(values, size=n_rows, p=probabilities)
        
        return data
    
    def _generate_datetime(self, feat: Dict[str, Any], n_rows: int) -> pd.Series:
        """Generate datetime feature based on its description"""
        min_date = pd.to_datetime(feat['min_date'])
        max_date = pd.to_datetime(feat['max_date'])
        
        # Generate random timestamps within range
        time_range = (max_date - min_date).total_seconds()
        random_seconds = np.random.uniform(0, time_range, n_rows)
        
        dates = [min_date + pd.Timedelta(seconds=s) for s in random_seconds]
        
        return pd.Series(dates)
    
    def _apply_missing_values(self):
        """Apply missing values based on the description"""
        if 'columns_with_missing' not in self.description['missing_data']:
            return
        
        for col, info in self.description['missing_data']['columns_with_missing'].items():
            if col not in self.df.columns:
                continue
            
            # Calculate number of missing values to insert
            n_missing = int(len(self.df) * info['percentage'] / 100)
            
            # Randomly select indices to set as missing
            missing_indices = np.random.choice(
                self.df.index,
                size=n_missing,
                replace=False
            )
            
            self.df.loc[missing_indices, col] = np.nan
    
    def apply_correlations(self, target_correlations: List[Dict[str, Any]] = None):
        """
        Attempt to introduce correlations between features
        Note: This is a simplified approach and may not perfectly match original correlations
        
        Args:
            target_correlations: List of correlation specifications from description
        """
        if target_correlations is None:
            if 'strong_correlations' in self.description['correlations']:
                target_correlations = self.description['correlations']['strong_correlations']
            else:
                return
        
        for corr_spec in target_correlations:
            feat1 = corr_spec['feature1']
            feat2 = corr_spec['feature2']
            target_corr = corr_spec['correlation']
            
            if feat1 not in self.df.columns or feat2 not in self.df.columns:
                continue
            
            # Only works for numerical features
            if not pd.api.types.is_numeric_dtype(self.df[feat1]) or \
               not pd.api.types.is_numeric_dtype(self.df[feat2]):
                continue
            
            # Get current data
            data1 = self.df[feat1].values
            data2 = self.df[feat2].values
            
            # Introduce correlation using Cholesky decomposition approach
            # This is a simplified version
            try:
                # Standardize
                data1_std = (data1 - np.nanmean(data1)) / np.nanstd(data1)
                data2_std = (data2 - np.nanmean(data2)) / np.nanstd(data2)
                
                # Create correlated version
                data2_corr = target_corr * data1_std + np.sqrt(1 - target_corr**2) * data2_std
                
                # Rescale back to original range
                data2_new = data2_corr * np.nanstd(data2) + np.nanmean(data2)
                
                # Update
                self.df[feat2] = data2_new
            except:
                # If correlation introduction fails, skip
                pass
    
    def get_description_summary(self) -> str:
        """Get a summary of what will be generated"""
        lines = []
        lines.append("SYNTHETIC DATA GENERATION PLAN")
        lines.append("=" * 80)
        lines.append(f"Original dataset: {self.description['metadata']['name']}")
        lines.append(f"Rows to generate: {self.description['metadata']['rows']:,}")
        lines.append(f"Total columns: {self.description['metadata']['columns']}")
        lines.append("")
        lines.append(f"Numerical features: {len(self.description['numerical_features'])}")
        lines.append(f"Categorical features: {len(self.description['categorical_features'])}")
        lines.append(f"Datetime features: {len(self.description['datetime_features'])}")
        lines.append("=" * 80)
        
        return "\n".join(lines)


def main():
    """Example usage"""
    print("SYNTHETIC DATA GENERATOR")
    print("=" * 80)
    print("""
This script generates synthetic data based on dataset descriptions.

Usage:
    1. Copy the .json description file from your work computer
    2. Run this script with the path to that file
    3. Generate synthetic data with matching properties
    
Example:
    generator = SyntheticDataGenerator('dataset_description.json')
    synthetic_df = generator.generate(n_rows=1000)
    synthetic_df.to_csv('synthetic_data.csv', index=False)
    """)
    print("=" * 80)
    print()
    
    # Try to find a description file
    import os
    if os.path.exists('dataset_description.json'):
        print("Found dataset_description.json, generating example...")
        
        generator = SyntheticDataGenerator('dataset_description.json')
        print(generator.get_description_summary())
        print()
        
        # Generate synthetic data
        print("Generating synthetic data...")
        synthetic_df = generator.generate(n_rows=500)
        
        print(f"Generated {len(synthetic_df)} rows")
        print(f"Columns: {list(synthetic_df.columns)}")
        print()
        print("First few rows:")
        print(synthetic_df.head(10))
        print()
        
        # Apply correlations if any
        if 'strong_correlations' in generator.description['correlations']:
            if generator.description['correlations']['strong_correlations']:
                print("Applying correlations...")
                generator.apply_correlations()
        
        # Save
        synthetic_df.to_csv('synthetic_data.csv', index=False)
        print("Saved to: synthetic_data.csv")
        
        # Show comparison statistics
        print("\nCOMPARISON (Original vs Synthetic):")
        print("=" * 80)
        for feat in generator.description['numerical_features']:
            col = feat['name']
            if col in synthetic_df.columns:
                print(f"\n{col}:")
                print(f"  Original mean: {feat['statistics']['mean']:.4f}")
                print(f"  Synthetic mean: {synthetic_df[col].mean():.4f}")
                print(f"  Original std: {feat['statistics']['std']:.4f}")
                print(f"  Synthetic std: {synthetic_df[col].std():.4f}")
    else:
        print("No description file found. Please provide a dataset_description.json file.")
        print()
        print("You can generate one using the dataset_descriptor.py script on your work computer.")


if __name__ == "__main__":
    main()
