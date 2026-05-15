import streamlit as st
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

# LOAD DATASET
df = pd.read_csv("train.csv")

# SELECT FEATURES
X = df[[
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt"
]]

# TARGET
y = df["SalePrice"]

# TRAIN TEST SPLIT
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TRAIN MODEL
model = DecisionTreeRegressor(
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

model.fit(x_train, y_train)

# CREATE PKL FILE
pickle.dump(model, open("decision_tree_model.pkl", "wb"))

# LOAD PKL FILE
loaded_model = pickle.load(open("decision_tree_model.pkl", "rb"))

# STREAMLIT TITLE
st.title("House Price Prediction App")

st.write("Enter House Details")

# USER INPUTS
OverallQual = st.number_input("Overall Quality", min_value=1, max_value=10)

GrLivArea = st.number_input("Ground Living Area")

GarageCars = st.number_input("Garage Cars")

TotalBsmtSF = st.number_input("Total Basement Area")

FullBath = st.number_input("Full Bathrooms")

YearBuilt = st.number_input("Year Built")

# PREDICT BUTTON
if st.button("Predict House Price"):

    input_data = [[
        OverallQual,
        GrLivArea,
        GarageCars,
        TotalBsmtSF,
        FullBath,
        YearBuilt
    ]]

    prediction = loaded_model.predict(input_data)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")