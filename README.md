# Diabetes Progression Prediction with Decision Tree

This is a **Streamlit web application** that demonstrates the use of a **Decision Tree Regressor** on the Diabetes dataset from `scikit-learn`.  
The app allows users to explore the dataset, train baseline and tuned models, visualize a decision tree, and predict diabetes progression for new data.

---

## 🚀 Features

- Load and explore the Diabetes dataset
- Split data into training and testing sets
- Train a **baseline Decision Tree Regressor**
- Perform **hyperparameter tuning** using `GridSearchCV`
- Evaluate model performance (R², MAE, MSE)
- Visualize the trained decision tree
- **Interactive prediction**: Users can input new feature values and predict diabetes progression

---

## 📂 Project Structure

```
Diabetes-Prediction-with-Decision-Tree-Regressor/
│
├── app.py            # Main Streamlit application
├── notebook           # Jupyter notebook for exploration and analysis
│   └── diabetes_analysis.ipynb
├── requirements.txt   # Python dependencies
└── README.md         # Project documentation
```

## Dependencies

Python >= 3.8

pandas

numpy

matplotlib

seaborn

scikit-learn

streamlit
