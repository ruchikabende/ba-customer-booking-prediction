import pandas as pd, numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance

df=pd.read_csv('/mnt/user-data/uploads/customer_booking.csv',encoding='ISO-8859-1')
df['is_weekend']=df.flight_day.isin(['Sat','Sun']).astype(int)
df['total_extras']=df[['wants_extra_baggage','wants_preferred_seat','wants_in_flight_meals']].sum(axis=1)
df['stay_per_flight_hr']=df.length_of_stay/df.flight_duration
df['lead_per_pax']=df.purchase_lead/df.num_passengers
df['route_origin']=df.route.str[:3]
df['is_origin_match']=0
top=df.booking_origin.value_counts().head(12).index
df['booking_origin_g']=df.booking_origin.where(df.booking_origin.isin(top),'Other')
y=df.booking_complete
X=df.drop(columns=['booking_complete','route','route_origin','is_origin_match','booking_origin','flight_day'])
X=pd.concat([X,pd.get_dummies(df[['sales_channel','trip_type','booking_origin_g']].astype(str)).astype(int)],axis=1).drop(columns=['sales_channel','trip_type','booking_origin_g'])
X['flight_day']=df.flight_day.map({d:i for i,d in enumerate(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])})
print(X.shape)
rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=5,class_weight='balanced_subsample',n_jobs=-1,random_state=42)
cv=StratifiedKFold(5,shuffle=True,random_state=42)
r=cross_validate(rf,X,y,cv=cv,scoring=['roc_auc','accuracy','precision','recall','f1'],n_jobs=1)
res={k.replace('test_',''):(v.mean(),v.std()) for k,v in r.items() if k.startswith('test_')}
print(res)
# baseline accuracy
print('baseline',1-y.mean())
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
rf.fit(Xtr,ytr)
p=rf.predict_proba(Xte)[:,1]
print('holdout AUC',roc_auc_score(yte,p))
imp=pd.Series(rf.feature_importances_,index=X.columns).sort_values(ascending=False)
print(imp.head(15))
pi=permutation_importance(rf,Xte,yte,scoring='roc_auc',n_repeats=5,random_state=42,n_jobs=-1)
pis=pd.Series(pi.importances_mean,index=X.columns).sort_values(ascending=False)
print(pis.head(10))
json.dump({k:list(v) for k,v in res.items()},open('res.json','w'))
imp.to_csv('imp.csv')
t=imp.head(10)[::-1]
fig,ax=plt.subplots(figsize=(6,4.2),dpi=200)
cols=['#1F3A5F' if i>=len(t)-3 else '#8FA3BF' for i in range(len(t))]
ax.barh(t.index,t.values,color=cols)
ax.set_xlabel('Mean decrease in impurity'); 
for s in ['top','right']:ax.spines[s].set_visible(False)
plt.tight_layout();plt.savefig('imp.png')
