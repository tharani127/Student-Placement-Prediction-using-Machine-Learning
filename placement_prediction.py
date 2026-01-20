import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
data=pd.read_csv("placement_data.csv")
x=data[["CGPA","INTERSHIP","COMMUNICATION"]]
y=data["PLACED"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=1)
model=LogisticRegression()
model.fit(x_train,y_train)
print("Model trained successfully")
student=[[2,0,4]]
result=model.predict(student)
if result[0]==1:
    print("student will get placed")
else:
    print("student will not get placed")
accuracy=accuracy_score(y_test,model.predict(x_test))
print("model accuracy",accuracy)