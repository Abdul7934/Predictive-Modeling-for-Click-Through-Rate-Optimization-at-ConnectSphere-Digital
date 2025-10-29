#!/usr/bin/env python3
"""
ConnectSphere Digital - Click-Through Rate Prediction Model
===========================================================

This project develops a logistic regression model to predict the likelihood 
of users clicking on online advertisements, enabling optimized ad targeting 
and improved Return on Ad Spend (ROAS).

Author: Data Science Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import warnings
warnings.filterwarnings('ignore')

class CTRPredictor:
    """
    Click-Through Rate Prediction Model for ConnectSphere Digital
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def load_and_explore_data(self, filepath='advertising.csv'):
        """Load and perform initial exploration of the advertising dataset"""
        print("=" * 60)
        print("CONNECTSPHERE DIGITAL - CTR PREDICTION PROJECT")
        print("=" * 60)
        
        # Load data
        self.df = pd.read_csv(filepath)
        print(f"\n📊 Dataset loaded successfully!")
        print(f"Shape: {self.df.shape}")
        
        # Display basic info
        print(f"\n📋 Dataset Overview:")
        print(f"- Total records: {len(self.df):,}")
        print(f"- Features: {self.df.shape[1]}")
        print(f"- Target variable: 'Clicked on Ad'")
        
        # Show first few rows
        print(f"\n🔍 Sample Data:")
        print(self.df.head())
        
        # Data types and missing values
        print(f"\n📈 Data Information:")
        print(self.df.info())
        
        return self.df
    
    def analyze_target_distribution(self):
        """Analyze the distribution of the target variable"""
        print(f"\n🎯 Target Variable Analysis:")
        target_counts = self.df['Clicked on Ad'].value_counts()
        target_pct = self.df['Clicked on Ad'].value_counts(normalize=True) * 100
        
        print(f"Click Distribution:")
        print(f"- No Click (0): {target_counts[0]:,} ({target_pct[0]:.1f}%)")
        print(f"- Click (1): {target_counts[1]:,} ({target_pct[1]:.1f}%)")
        
        # Visualization
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        target_counts.plot(kind='bar', color=['#ff6b6b', '#4ecdc4'])
        plt.title('Click Distribution (Count)')
        plt.xlabel('Clicked on Ad')
        plt.ylabel('Count')
        plt.xticks([0, 1], ['No Click', 'Click'], rotation=0)
        
        plt.subplot(1, 2, 2)
        plt.pie(target_counts.values, labels=['No Click', 'Click'], 
                autopct='%1.1f%%', colors=['#ff6b6b', '#4ecdc4'])
        plt.title('Click Distribution (Percentage)')
        
        plt.tight_layout()
        plt.savefig('target_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.pause(2)  # Pause to allow viewing
        
        return target_counts, target_pct
    
    def perform_eda(self):
        """Perform comprehensive exploratory data analysis"""
        print(f"\n🔬 Exploratory Data Analysis:")
        
        # Numerical features analysis
        numerical_features = ['Daily Time Spent on Site', 'Age', 'Area Income', 'Daily Internet Usage']
        
        print(f"\n📊 Numerical Features Statistics:")
        print(self.df[numerical_features + ['Clicked on Ad']].describe())
        
        # Correlation analysis
        plt.figure(figsize=(15, 10))
        
        # Correlation heatmap
        plt.subplot(2, 3, 1)
        corr_matrix = self.df[numerical_features + ['Clicked on Ad']].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Feature Correlation Matrix')
        
        # Distribution plots for each numerical feature
        for i, feature in enumerate(numerical_features):
            plt.subplot(2, 3, i + 2)
            
            # Separate by target variable
            clicked = self.df[self.df['Clicked on Ad'] == 1][feature]
            not_clicked = self.df[self.df['Clicked on Ad'] == 0][feature]
            
            plt.hist(not_clicked, alpha=0.7, label='No Click', bins=30, color='#ff6b6b')
            plt.hist(clicked, alpha=0.7, label='Click', bins=30, color='#4ecdc4')
            plt.title(f'{feature} Distribution')
            plt.xlabel(feature)
            plt.ylabel('Frequency')
            plt.legend()
        
        plt.tight_layout()
        plt.savefig('eda_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.pause(3)  # Pause to allow viewing
        
        # Statistical insights
        print(f"\n📈 Key Insights by Click Behavior:")
        for feature in numerical_features:
            clicked_mean = self.df[self.df['Clicked on Ad'] == 1][feature].mean()
            not_clicked_mean = self.df[self.df['Clicked on Ad'] == 0][feature].mean()
            
            print(f"\n{feature}:")
            print(f"  - Clicked: {clicked_mean:.2f}")
            print(f"  - Not Clicked: {not_clicked_mean:.2f}")
            print(f"  - Difference: {clicked_mean - not_clicked_mean:.2f}")
    
    def prepare_features(self):
        """Prepare features for machine learning"""
        print(f"\n🔧 Feature Engineering:")
        
        # Select relevant features for modeling
        feature_columns = ['Daily Time Spent on Site', 'Age', 'Area Income', 'Daily Internet Usage', 'Male']
        target_column = 'Clicked on Ad'
        
        # Prepare feature matrix and target vector
        X = self.df[feature_columns].copy()
        y = self.df[target_column].copy()
        
        print(f"Selected features: {feature_columns}")
        print(f"Feature matrix shape: {X.shape}")
        print(f"Target vector shape: {y.shape}")
        
        # Check for missing values
        missing_values = X.isnull().sum()
        if missing_values.sum() > 0:
            print(f"\n⚠️  Missing values found:")
            print(missing_values[missing_values > 0])
        else:
            print(f"\n✅ No missing values found")
        
        self.feature_names = feature_columns
        return X, y
    
    def split_and_scale_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train/test sets and scale features"""
        print(f"\n📊 Data Splitting and Scaling:")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"✅ Features scaled using StandardScaler")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_model(self, X_train, y_train):
        """Train the logistic regression model"""
        print(f"\n🤖 Model Training:")
        
        # Initialize and train logistic regression
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.model.fit(X_train, y_train)
        
        print(f"✅ Logistic Regression model trained successfully")
        
        # Display model coefficients
        print(f"\n📊 Model Coefficients:")
        coefficients = pd.DataFrame({
            'Feature': self.feature_names,
            'Coefficient': self.model.coef_[0],
            'Abs_Coefficient': np.abs(self.model.coef_[0])
        }).sort_values('Abs_Coefficient', ascending=False)
        
        print(coefficients)
        
        return self.model
    
    def evaluate_model(self, X_train, X_test, y_train, y_test):
        """Comprehensive model evaluation"""
        print(f"\n📈 Model Evaluation:")
        
        # Predictions
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        y_test_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        precision = precision_score(y_test, y_test_pred)
        recall = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        auc_score = roc_auc_score(y_test, y_test_proba)
        
        # Display results
        print(f"\n🎯 Performance Metrics:")
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"AUC-ROC: {auc_score:.4f}")
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"\n🔄 Cross-Validation Results:")
        print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Detailed classification report
        print(f"\n📋 Detailed Classification Report:")
        print(classification_report(y_test, y_test_pred, target_names=['No Click', 'Click']))
        
        # Visualizations
        self._plot_evaluation_metrics(y_test, y_test_pred, y_test_proba)
        
        return {
            'accuracy': test_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_roc': auc_score
        }
    
    def _plot_evaluation_metrics(self, y_true, y_pred, y_proba):
        """Plot evaluation metrics visualizations"""
        plt.figure(figsize=(15, 5))
        
        # Confusion Matrix
        plt.subplot(1, 3, 1)
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Click', 'Click'],
                   yticklabels=['No Click', 'Click'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # ROC Curve
        plt.subplot(1, 3, 2)
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc_score = roc_auc_score(y_true, y_proba)
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        
        # Feature Importance
        plt.subplot(1, 3, 3)
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': np.abs(self.model.coef_[0])
        }).sort_values('Importance', ascending=True)
        
        plt.barh(importance_df['Feature'], importance_df['Importance'], color='skyblue')
        plt.title('Feature Importance (|Coefficients|)')
        plt.xlabel('Absolute Coefficient Value')
        
        plt.tight_layout()
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.pause(3)  # Pause to allow viewing
    
    def business_insights(self):
        """Generate business insights and recommendations"""
        print(f"\n💼 Business Insights & Recommendations:")
        print("=" * 50)
        
        # Feature importance analysis
        feature_importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Coefficient': self.model.coef_[0],
            'Impact': ['Positive' if coef > 0 else 'Negative' for coef in self.model.coef_[0]]
        })
        
        print(f"\n🎯 Key Factors Influencing Click Behavior:")
        for _, row in feature_importance.iterrows():
            direction = "increases" if row['Impact'] == 'Positive' else "decreases"
            print(f"- {row['Feature']}: {direction} click probability (coef: {row['Coefficient']:.3f})")
        
        print(f"\n📊 Strategic Recommendations:")
        print(f"1. Target users with lower daily internet usage for higher CTR")
        print(f"2. Focus on users spending less time on sites (quick browsers)")
        print(f"3. Consider age demographics in campaign targeting")
        print(f"4. Optimize ad placement based on income levels")
        print(f"5. Implement gender-specific targeting strategies")
        
        print(f"\n💰 Expected Business Impact:")
        print(f"- Improved targeting precision: ~{self.model.score(self.X_test_scaled, self.y_test)*100:.1f}% accuracy")
        print(f"- Reduced wasted ad spend through better user selection")
        print(f"- Enhanced ROAS through data-driven campaign optimization")
        print(f"- Competitive advantage through predictive analytics")
    
    def predict_new_users(self, user_data):
        """Predict click probability for new users"""
        if self.model is None:
            raise ValueError("Model not trained yet. Please train the model first.")
        
        # Scale the input data
        user_data_scaled = self.scaler.transform(user_data)
        
        # Make predictions
        predictions = self.model.predict(user_data_scaled)
        probabilities = self.model.predict_proba(user_data_scaled)[:, 1]
        
        return predictions, probabilities
    
    def run_complete_analysis(self):
        """Run the complete CTR prediction analysis"""
        # Load and explore data
        self.load_and_explore_data()
        
        # Analyze target distribution
        self.analyze_target_distribution()
        
        # Perform EDA
        self.perform_eda()
        
        # Prepare features
        X, y = self.prepare_features()
        
        # Split and scale data
        self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test = self.split_and_scale_data(X, y)
        
        # Train model
        self.train_model(self.X_train_scaled, self.y_train)
        
        # Evaluate model
        metrics = self.evaluate_model(self.X_train_scaled, self.X_test_scaled, 
                                    self.y_train, self.y_test)
        
        # Generate business insights
        self.business_insights()
        
        return metrics

def main():
    """Main execution function"""
    # Initialize the CTR predictor
    ctr_predictor = CTRPredictor()
    
    # Run complete analysis
    results = ctr_predictor.run_complete_analysis()
    
    print(f"\n🎉 Analysis Complete!")
    print(f"Model ready for deployment and real-time predictions.")
    
    # Example prediction for new users
    print(f"\n🔮 Example Prediction:")
    sample_user = np.array([[68.95, 35, 61833.9, 256.09, 0]])  # Sample user data
    prediction, probability = ctr_predictor.predict_new_users(sample_user)
    
    print(f"Sample User Profile:")
    print(f"- Daily Time on Site: 68.95 minutes")
    print(f"- Age: 35 years")
    print(f"- Area Income: $61,833.90")
    print(f"- Daily Internet Usage: 256.09 minutes")
    print(f"- Gender: Female")
    print(f"\nPrediction: {'Will Click' if prediction[0] == 1 else 'Will Not Click'}")
    print(f"Click Probability: {probability[0]:.3f}")

if __name__ == "__main__":
    main()