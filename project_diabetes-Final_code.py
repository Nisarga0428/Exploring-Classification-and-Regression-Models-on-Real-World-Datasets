#!/usr/bin/env python
# coding: utf-8

# In[1]:


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 
import random
import seaborn as sns
import scipy
from scipy.stats import pearsonr
import sklearn

from sklearn import datasets, linear_model
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# In[2]:


#pip install imblearn


# In[3]:


df = pd.read_csv('CDS_Diabetes_health_indicator.csv')


# In[4]:


df.info()
df.describe()


# In[5]:


df


# In[6]:


df['Diabetes_012'].value_counts()

##before count


# In[7]:


sns.countplot(x='Diabetes_012', data=df)

# 0 - Healthy
# 1 - pre-diabetic
# 2 - Diabetic

#imbalanced set of data


# In[8]:


df.duplicated().sum()


# In[9]:


df[df.duplicated()]["Diabetes_012"].value_counts()

##duplicated count


# In[10]:


df.drop_duplicates(inplace=True)


# In[11]:


df['Diabetes_012'].value_counts()

##after removing duplicates


# In[12]:


#check for null values
df.isnull().sum()


# In[13]:


fig, axes = plt.subplots(nrows=7, ncols=3, figsize=(15,20))
fig.subplots_adjust(hspace =.2, wspace=.5)

axes = axes.ravel()
for i, col in enumerate(df.columns[1:22]):
    _= sns.boxplot(y=col, x='Diabetes_012', data=df, ax=axes[i])


# In[14]:


#outliers that can be handled for BMI, mental-health from observing the above plot

df_outlier=df.copy()

# BMI
df_outlier_bmi=df_outlier[df_outlier['BMI']<60]
df_outlier_bmi['Diabetes_012'].value_counts()



# In[15]:


fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(5,4))
fig.subplots_adjust(hspace =.2, wspace=.5)

sns.boxplot(y='BMI', x='Diabetes_012', data=df_outlier_bmi)


# In[16]:


# Mental-health
df_outlier_MH=df_outlier_bmi[df_outlier_bmi['MentHlth']<20]
df_outlier_MH['Diabetes_012'].value_counts()


# In[17]:


fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(5,4))
fig.subplots_adjust(hspace =.2, wspace=.5)

sns.boxplot(y='MentHlth', x='Diabetes_012', data=df_outlier_MH)


# In[18]:


df=df_outlier_MH.copy()


# In[19]:


corrMatt = df.corr()

# Generate a mask for the upper triangle
#mask = np.zeros_like(corrMatt)
#mask[np.triu_indices_from(mask)] = True

# Set up the matplotlib figure
fig, ax = plt.subplots(figsize=(40, 30))
sns.set(font_scale=1.5)
plt.title('DIabetic Indicator Feature Correlation')

# Generate a custom diverging colormap
cmap = sns.diverging_palette(200, 110, as_cmap=True)

# Draw the heatmap with the mask and correct aspect ratio
sns.heatmap(corrMatt,square=False,vmax=1.2, cmap=cmap, ax=ax, annot=True, fmt='.2g', linewidths=1);


# In[20]:


#Correlation of Features with Target variable to find out the strength of the variables
df.drop('Diabetes_012', axis=1).corrwith(df.Diabetes_012).plot(kind='barh', grid=True, figsize=(15, 15), title="Correlation - Diabetic indicators",color="navy")

# highly correlated (5 features)
# lowest correlation -  physical activty, fruits, veggies, alcohol consumption, anyhealthcare, nodocbccost and gender



# In[21]:


#df= df.sample(n=100000, random_state=42)


# In[22]:


X = df.iloc[:,1:]
y = df.iloc[:,0]


# In[23]:


#### feature selection method - chi2

from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2
#from sklearn.feature_selection import f_classif

Best = SelectKBest(score_func=chi2, k='all')
fs = Best.fit(X,y)

df_scores = pd.DataFrame(fs.scores_)
df_columns = pd.DataFrame(X.columns)

#concatenating both the dataframe
f_Scores = pd.concat([df_columns,df_scores],axis=1)
f_Scores.columns = ['Feature','Score']

n= len(fs.scores_)
print (n)
f_Scores.sort_values(by=['Score']).iloc[n:0:-1]



# In[24]:


# drop columns based on correlation matrix, feature and manual selection
# -- FS Chi2 :>> Gender, Fruits, Veggies, cholcheck, NoDocbcCost, smoker
# -- CORRE :>> physical activty, fruits, veggies, alcohol consumption, anyhealthcare, nodocbccost and gender
# -- Manual :>> Cholcheck, nodocbccost, anyhealthcare, Education  

##'PhysActivity','Education'
X = df.drop(columns= ['Sex','Fruits','Veggies','CholCheck','NoDocbcCost','Diabetes_012' ], axis = 1)
#'Sex','Fruits','Veggies','CholCheck',
#'AnyHealthcare','NoDocbcCost','Smoker'

## Y variable
y = df['Diabetes_012']



# In[25]:


#data oversampled to compensate with the imbalance in the distribution of the classes.

from imblearn.over_sampling import RandomOverSampler

OverS=RandomOverSampler(random_state=42, sampling_strategy='auto')
X_over,y_over=OverS.fit_resample(X,y)

df_Y = pd.DataFrame(y_over)
df_Y['Diabetes_012'].value_counts()



# In[26]:


# Feature normalisation

X = X_over.iloc[:,:].values
y = y_over.iloc[:].values

scaler = StandardScaler()
Xs = scaler.fit_transform(X)
Xs


# In[27]:


#Splitting Data
# Test- 20
# train - 80

X_train, X_test, y_train_label, y_test_label = train_test_split(Xs, y, test_size=0.2,random_state=42)

fig,ax=plt.subplots(1,figsize=(20,8))
sns.boxplot(data=X,ax=ax)


# # Models

# In[28]:


from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix,classification_report



# ## 1. Logistic Regression

# In[29]:


from sklearn.linear_model import LogisticRegression

# Create a logistic regression model
logist = LogisticRegression(C=1.0)

#(C=1.0, max_iter=500, solver ='liblinear', multiclass = 'ovr')
# Fit the model on the training data
logist.fit(X_train, y_train_label)


# Make predictions on the test data
y_pred = logist.predict(X_test)


# Calculate the accuracy
logist_test = logist.score(X_test, y_test_label)
logist_train = logist.score(X_train, y_train_label)

# Display the accuracy
print('Logistic Regression:')
print('Accuracy Test {:03.2f}'.format(logist_test))
print('Accuracy train {:03.2f}'.format(logist_train))

#confusion Matrix Plot 
conf_matrix = confusion_matrix(y_test_label, y_pred)

# Define class labels
class_labels = [f'Class {i}' for i in range(len(np.unique(y)))]

# Plot the confusion matrix using seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['healthy','pre-diabetic','diabetic'], yticklabels=['healthy','pre-diabetic','diabetic'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


print(classification_report(y_test_label, y_pred ))


# ## 2. Decision tree 

# In[30]:


from sklearn.tree import DecisionTreeClassifier

# Create a Decision Tree model
dectree = DecisionTreeClassifier(criterion='gini',max_depth=40, random_state=42)
# Fit the model on the training data
dectree.fit(X_train, y_train_label)


# Make predictions on the test data
#dectree.predict_proba(X_test)
y_pred = dectree.predict(X_test)

dectree_test = dectree.score(X_test, y_test_label)
dectree_train = dectree.score(X_train, y_train_label)

# Display the accuracy
print ('Decision Tree:')
print('Accuracy Test {:03.2f}'.format(dectree_test))
print('Accuracy train {:03.2f}'.format(dectree_train))


#confusion Matrix Plot 
conf_matrix = confusion_matrix(y_test_label, y_pred)

# Define class labels
class_labels = [f'Class {i}' for i in range(len(np.unique(y)))]

# Plot the confusion matrix using seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['healthy','pre-diabetic','diabetic'], yticklabels=['healthy','pre-diabetic','diabetic'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


print(classification_report(y_test_label, y_pred ))


# In[31]:


#from sklearn import tree
#text_rep= tree.export_text(dectree)
#print(text_rep)
#tree.plot_tree(dectree)


# In[32]:


#feature_importances = dectree.feature_importances_
#for feature, importance in zip(X.columns, feature_importances):
#print(f"{feature}: {importance:.4f}")


# ## 3. K-Nearest Neighbor

# In[33]:


from sklearn.neighbors import KNeighborsClassifier
knn_clf = KNeighborsClassifier(n_neighbors=2, algorithm= 'auto')
knn_clf.fit(X_train, y_train_label)

# Make predictions on the test data
y_pred = knn_clf.predict(X_test)

knn_clf_test = knn_clf.score(X_test, y_test_label)
knn_clf_train = knn_clf.score(X_train, y_train_label)

print ('K-Nearest Neighbor:')
print('Accuracy Test {:03.2f}'.format(knn_clf_test))
print('Accuracy Train {:03.2f}'.format(knn_clf_train))


#confusion Matrix Plot 
conf_matrix = confusion_matrix(y_test_label, y_pred)

# Define class labels
class_labels = [f'Class {i}' for i in range(len(np.unique(y)))]

# Plot the confusion matrix using seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['healthy','pre-diabetic','diabetic'], yticklabels=['healthy','pre-diabetic','diabetic'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


print(classification_report(y_test_label, y_pred ))


# ## 4. Multi-Layer Perceptron Neural network

# In[34]:


from sklearn.neural_network import MLPClassifier

mlp_clf = MLPClassifier(random_state=42,hidden_layer_sizes=(100,50,25,10), 
                        max_iter=300, activation='relu', early_stopping=True)
mlp_clf.fit(X_train, y_train_label)
mlp_clf.predict_proba(X_test)

# Make predictions on the test data
y_pred = mlp_clf.predict(X_test)

mlp_test = mlp_clf.score(X_test, y_test_label)
mlp_train = mlp_clf.score(X_train, y_train_label)

print ('Multi-Layer Perceptron Neural network:')
print('The classifier accuracy test score of MLP is {:03.2f}'.format(mlp_test))
print('The classifier accuracy train score of MLP is {:03.2f}'.format(mlp_train ))


#confusion Matrix Plot 
conf_matrix = confusion_matrix(y_test_label, y_pred)

# Define class labels
class_labels = [f'Class {i}' for i in range(len(np.unique(y)))]

# Plot the confusion matrix using seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['healthy','pre-diabetic','diabetic'], yticklabels=['healthy','pre-diabetic','diabetic'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


print(classification_report(y_test_label, y_pred ))


# ## 5. Support Vector Machine

# In[35]:


df_svm= df.sample(n=50000, random_state=42)


# In[36]:


######SVM
#drop columns on sample data

X_svm = df_svm.drop(columns= ['Sex','Fruits','Veggies','CholCheck','NoDocbcCost','Diabetes_012' ], axis = 1)
#'Sex','Fruits','Veggies','CholCheck',
#'AnyHealthcare','NoDocbcCost','Smoker'
y_svm = df_svm['Diabetes_012']


# In[37]:


## to be tested for SVM/ Normalisation

X_svm = X_svm.iloc[:,:].values
y_svm = y_svm.iloc[:].values

scaler = StandardScaler()
Xs_svm = scaler.fit_transform(X_svm)
Xs_svm


#df_sample


# In[38]:


# Split test and train data

X_train_svm, X_test_svm, y_train_svm, y_test_svm = train_test_split(Xs_svm, y_svm, test_size=0.2,random_state=42)


# In[39]:


from sklearn.svm import SVC

# Create an SVM model with specified parameters
SVM = SVC(kernel='linear', class_weight='balanced',degree=2, probability=False, cache_size=1000)
          
          ##gamma='auto',degree=3, , probability=True)

# Fit the model on the training data
SVM.fit(X_train_svm, y_train_svm)

# Make predictions on the test data
y_pred = SVM.predict(X_test_svm)

SVM_test = SVM.score(X_test_svm, y_test_svm)
SVM_train = SVM.score(X_train_svm, y_train_svm)

# Display the accuracy
print ('Support Vector Machine:')
print('Accuracy Test {:03.2f}'.format(SVM_test))
print('Accuracy Train {:03.2f}'.format(SVM_train))

#confusion Matrix Plot 
conf_matrix = confusion_matrix(y_test_svm, y_pred)

# Define class labels
class_labels = [f'Class {i}' for i in range(len(np.unique(y)))]

# Plot the confusion matrix using seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['healthy','pre-diabetic','diabetic'], yticklabels=['healthy','pre-diabetic','diabetic'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


print(classification_report(y_test_svm, y_pred ))


# # K-Fold Cross Validation

# In[40]:


from sklearn.model_selection import cross_val_score, KFold

kf = KFold(n_splits=5, shuffle=True, random_state=42)


# ## 1. Logistic Regression

# In[41]:


##logistic regression


score_log = cross_val_score(logist, X_train, y_train_label, cv=kf)

print ("Logistic Regression:")
print("Cross-validated Scores:", score_log)
print("Cross-validated Avg Scores {:03.2f}".format( np.mean(score_log)))


# ## 2. Decision Tree

# In[42]:


## Decision Tree


score_dectree = cross_val_score(dectree, X_train, y_train_label, cv=kf)

print ("Decision Tree:")
print("Cross-validated Scores:", score_dectree)
print("Cross-validated Avg Scores {:03.2f}".format( np.mean(score_dectree)))


# ## 3. K-Nearest Neighbor

# In[43]:


## KNN


score_knn = cross_val_score(knn_clf, X_train, y_train_label, cv=kf)

print ("K-Nearest Neighbor:")
print("Cross-validated Scores:", score_knn)
print("Cross-validated Avg Scores {:03.2f}".format( np.mean(score_knn)))


# ## 4. Multi-Layer Perceptron Neural network

# In[ ]:


## MLP

score_mlp = cross_val_score(mlp_clf, X_train, y_train_label, cv=kf)

print ("Multi-Layer Perceptron:")
print("Cross-validated Scores:", score_mlp)
print("Cross-validated Avg Scores {:03.2f}".format( np.mean(score_mlp)))


# ## 5. Support Vector Machine

# In[45]:


##SVM

kf_svm = KFold(n_splits=3, shuffle=True, random_state=42)

score_svm = cross_val_score(SVM, X_train_svm, y_train_svm, cv=kf_svm)

print ("Support Vector Machine:")
print("Cross-validated Scores:", score_svm)
print("Cross-validated Avg Scores {:03.2f}".format( np.mean(score_svm)))

