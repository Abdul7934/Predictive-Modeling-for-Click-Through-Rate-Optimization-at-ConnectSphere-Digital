# ConnectSphere Digital - Click-Through Rate Prediction Model

## Project Overview

This project develops a predictive model to optimize click-through rates (CTR) for ConnectSphere Digital's online advertising campaigns. Using machine learning techniques, specifically logistic regression, the model predicts the likelihood of users clicking on advertisements based on their demographic and behavioral characteristics.

## Business Problem

ConnectSphere Digital faces the challenge of inefficient ad spend, with a significant portion of the advertising budget allocated to users with low engagement probability. This untargeted approach leads to:
- Diminished campaign performance
- Lower Return on Ad Spend (ROAS)
- Reduced client satisfaction
- Competitive disadvantage

## Solution

The project implements a data-driven approach using logistic regression to:
- Predict user click probability
- Enable targeted advertising
- Optimize budget allocation
- Improve overall campaign performance

## Dataset Features

The model uses the following user characteristics:

### Demographic Features
- **Age**: User's age in years
- **Area Income**: User's average area income
- **Male**: Gender indicator (1 = Male, 0 = Female)

### Behavioral Features
- **Daily Time Spent on Site**: Average minutes spent on the website
- **Daily Internet Usage**: Average daily internet usage in minutes

### Target Variable
- **Clicked on Ad**: Binary indicator (1 = Clicked, 0 = Not Clicked)

## Model Performance

The logistic regression model achieves:
- **Accuracy**: ~91% on test data
- **Precision**: High precision for click prediction
- **Recall**: Balanced recall for both classes
- **AUC-ROC**: Strong discriminative ability

## Key Insights

### Factors Increasing Click Probability:
1. **Lower Daily Internet Usage**: Users with less internet usage are more likely to click
2. **Shorter Site Visit Duration**: Quick browsers show higher engagement
3. **Specific Age Demographics**: Certain age groups demonstrate higher CTR
4. **Income Level Correlation**: Income affects click behavior patterns

### Business Recommendations:
1. **Target Low-Usage Users**: Focus campaigns on users with lower daily internet usage
2. **Quick Browser Strategy**: Optimize for users who spend less time browsing
3. **Age-Based Segmentation**: Implement age-specific targeting strategies
4. **Income-Aware Campaigns**: Adjust messaging based on income demographics
5. **Gender-Specific Optimization**: Develop gender-targeted campaign strategies

## Installation & Usage

### Prerequisites
```bash
pip install -r requirements.txt
```

### Running the Analysis
```python
python ctr_prediction_project.py
```

### Using the Model
```python
from ctr_prediction_project import CTRPredictor

# Initialize predictor
predictor = CTRPredictor()

# Run complete analysis
results = predictor.run_complete_analysis()

# Make predictions for new users
user_data = [[68.95, 35, 61833.9, 256.09, 0]]  # [time_on_site, age, income, internet_usage, male]
prediction, probability = predictor.predict_new_users(user_data)
```

## Project Structure

```
├── advertising.csv              # Dataset
├── ctr_prediction_project.py    # Main analysis script
├── requirements.txt             # Python dependencies
└── README.md                   # Project documentation
```

## Model Workflow

1. **Data Loading & Exploration**: Load dataset and perform initial analysis
2. **Exploratory Data Analysis**: Understand feature distributions and relationships
3. **Feature Engineering**: Prepare features for machine learning
4. **Data Preprocessing**: Scale features and split data
5. **Model Training**: Train logistic regression model
6. **Model Evaluation**: Assess performance using multiple metrics
7. **Business Insights**: Generate actionable recommendations
8. **Prediction Interface**: Enable real-time predictions

## Expected Business Impact

### Immediate Benefits:
- **Improved Targeting Accuracy**: ~91% prediction accuracy
- **Reduced Wasted Spend**: Better user selection reduces ineffective impressions
- **Enhanced ROAS**: Data-driven optimization improves return on investment

### Long-term Advantages:
- **Competitive Edge**: Advanced analytics capabilities
- **Client Satisfaction**: Improved campaign performance
- **Scalable Solution**: Model can be applied across multiple campaigns
- **Data-Driven Culture**: Establishes analytics-first approach

## Technical Details

### Algorithm: Logistic Regression
- **Interpretability**: Clear coefficient interpretation for business insights
- **Efficiency**: Fast training and prediction
- **Probability Output**: Provides click probability scores
- **Scalability**: Handles large datasets effectively

### Evaluation Metrics:
- **Accuracy**: Overall prediction correctness
- **Precision**: Accuracy of positive predictions
- **Recall**: Coverage of actual positive cases
- **F1-Score**: Balanced precision-recall measure
- **AUC-ROC**: Discriminative ability across thresholds

### Cross-Validation:
- 5-fold cross-validation ensures model robustness
- Consistent performance across different data splits

## Future Enhancements

1. **Advanced Models**: Experiment with Random Forest, XGBoost
2. **Feature Engineering**: Create interaction terms and polynomial features
3. **Real-time Integration**: Deploy model for live campaign optimization
4. **A/B Testing**: Implement controlled experiments to validate improvements
5. **Automated Retraining**: Set up pipeline for model updates with new data

## Contact

For questions or support regarding this project, please contact the Data Science Team at ConnectSphere Digital.

---

**Note**: This model is designed for ConnectSphere Digital's specific use case and should be adapted for other contexts with appropriate validation and testing.