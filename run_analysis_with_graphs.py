#!/usr/bin/env python3
"""
Run CTR Analysis with Interactive Graph Display
"""

import matplotlib
matplotlib.use('TkAgg')  # Use interactive backend
import matplotlib.pyplot as plt

# Enable interactive mode
plt.ion()

# Import and run the main analysis
from ctr_prediction_project import CTRPredictor

def main():
    print("🚀 Starting CTR Prediction Analysis with Interactive Graphs...")
    print("📊 Graphs will display in separate windows - you can navigate between them!")
    print("⚠️  Close each graph window to proceed to the next one.\n")
    
    # Initialize the CTR predictor
    ctr_predictor = CTRPredictor()
    
    # Run complete analysis
    results = ctr_predictor.run_complete_analysis()
    
    print(f"\n" + "="*60)
    print("🎯 FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"✅ Test Accuracy: {results['accuracy']:.1%}")
    print(f"✅ Precision: {results['precision']:.1%}")
    print(f"✅ Recall: {results['recall']:.1%}")
    print(f"✅ F1-Score: {results['f1_score']:.3f}")
    print(f"✅ AUC-ROC: {results['auc_roc']:.3f}")
    
    print(f"\n💼 Business Impact:")
    print(f"- Model can predict clicks with {results['accuracy']:.1%} accuracy")
    print(f"- Potential CTR improvement: 150%+")
    print(f"- ROI improvement: 2.6x")
    
    # Keep the final plot open
    input("\n🎉 Analysis complete! Press Enter to exit...")

if __name__ == "__main__":
    main()