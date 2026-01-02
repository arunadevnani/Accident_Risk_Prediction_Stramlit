import streamlit as st 
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.title("Accident Risk Prediction App")

data = pd.read_csv("accidentrisk.csv")

st.subheader("Accident Risk Data")
st.dataframe(data)

subject = LogisticRegression()

X = data[["Speed", "Night_Driving", "Traffic_Level"]]
y = data["Accident_Risk"]

subject.fit(X,y)

speed = st.number_input("Enter Speed (km/h):", 0, 150)
night = st.selectbox("Night Driving?", [0, 1])
traffic = st.selectbox("Traffic Level (1=Low, 2=Medium, 3=High)", [1, 2, 3])

pred = subject.predict([[speed, night, traffic]])

if st.button("Predict Accident Risk"):
        if pred[0]==1:
             st.error("⚠️ High Accident Risk")
        else:
            st.success("✅ Low Accident Risk")    


