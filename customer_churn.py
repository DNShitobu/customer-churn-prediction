"""Customer Churn Prediction — scikit-learn (imbalanced data)"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve, average_precision_score, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import warnings; warnings.filterwarnings("ignore")

np.random.seed(42); n=3000
tenure=np.random.exponential(scale=24,size=n).clip(1,72).astype(int)
monthly=np.random.normal(65,20,n).clip(18,120)
total=tenure*monthly+np.random.normal(0,50,n)
n_prod=np.random.choice([1,2,3,4],n,p=[0.3,0.4,0.2,0.1])
calls=np.random.poisson(1.5,n)
contract=np.random.choice(["month-to-month","one-year","two-year"],n,p=[0.55,0.25,0.20])
internet=np.random.choice(["DSL","Fiber","No"],n,p=[0.35,0.45,0.20])
payment=np.random.choice(["credit_card","bank_transfer","e-check","mailed"],n)
p_churn=(0.3-0.004*tenure+0.003*monthly+0.05*calls+0.15*(contract=="month-to-month")-0.1*(contract=="two-year")+0.08*(internet=="Fiber")).clip(0.02,0.85)
churn=(np.random.rand(n)<p_churn).astype(int)

df=pd.DataFrame({"tenure":tenure,"monthly_charges":monthly.round(2),"total_charges":total.round(2),
  "num_products":n_prod,"support_calls":calls,"contract":contract,"internet_service":internet,"payment_method":payment,"churn":churn})
print(f"Shape: {df.shape}  Churn rate: {churn.mean():.2%}")

df_enc=df.copy()
for col in ["contract","internet_service","payment_method"]:
    df_enc[col]=LabelEncoder().fit_transform(df_enc[col])
df_enc["charges_per_tenure"]=df_enc["monthly_charges"]/df_enc["tenure"].clip(lower=1)
df_enc["high_support"]=(df_enc["support_calls"]>=3).astype(int)
fcols=[c for c in df_enc.columns if c!="churn"]
X,y=df_enc[fcols],df_enc["churn"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
scaler=StandardScaler()
X_train_s=scaler.fit_transform(X_train); X_test_s=scaler.transform(X_test)

models={"Logistic Regression":LogisticRegression(class_weight="balanced",max_iter=300,random_state=42),
        "Random Forest":RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42),
        "Gradient Boosting":GradientBoostingClassifier(n_estimators=100,random_state=42),
        "SVM":SVC(class_weight="balanced",probability=True,random_state=42)}

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(13,5)); results={}
for name,model in models.items():
    model.fit(X_train_s,y_train); y_pred=model.predict(X_test_s); y_proba=model.predict_proba(X_test_s)[:,1]
    acc=accuracy_score(y_test,y_pred); auc=roc_auc_score(y_test,y_proba); ap=average_precision_score(y_test,y_proba)
    results[name]={"acc":acc,"auc":auc,"ap":ap}
    fpr,tpr,_=roc_curve(y_test,y_proba); ax1.plot(fpr,tpr,label=f"{name} ({auc:.3f})")
    p,r,_=precision_recall_curve(y_test,y_proba); ax2.plot(r,p,label=f"{name} ({ap:.3f})")
    print(f"{name}: Acc={acc:.4f} AUC={auc:.4f} AP={ap:.4f}")

ax1.plot([0,1],[0,1],"k--"); ax1.set_title("ROC Curves"); ax1.legend(fontsize=8)
ax2.set_title("PR Curves"); ax2.legend(fontsize=8)
plt.tight_layout(); plt.savefig("curves.png",dpi=150,bbox_inches="tight"); plt.close()
print("\n✅ Done!")
