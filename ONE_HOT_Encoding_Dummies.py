#!/usr/bin/env python
# coding: utf-8

# # categorical variable encoding

# In[2]:


import pandas as pd


# In[8]:


tips_df=pd.read_csv(f"/Users/pritamkumarsaha/Downloads/tips.csv")
tips_df


# In[9]:


dummy_df=pd.get_dummies(tips_df)
dummy_df


# In[11]:


pd.get_dummies(tips_df,drop_first=True)


# # one hot encoding with scikit-learn

# In[13]:


from sklearn.preprocessing import OneHotEncoder


# In[15]:


oh_enc = OneHotEncoder(sparse_output = False)


# In[16]:


oh_enc_arr = oh_enc.fit_transform(tips_df[['sex','smoker','day','time']])
oh_enc_arr


# In[17]:


dummy_df.keys()


# In[20]:


oh_enc__df = pd.DataFrame(oh_enc_arr,columns = ['sex_Female', 'sex_Male', 'smoker_No',
       'smoker_Yes', 'day_Fri', 'day_Sat', 'day_Sun', 'day_Thur',
       'time_Dinner', 'time_Lunch'])
oh_enc__df


# # Part 2

# # Lable encoding & ordinal encoding

# In[23]:


import pandas as pd
from sklearn.preprocessing import LabelEncoder


# In[25]:


pd.set_option("display.max_rows",None)


# In[28]:


df=pd.read_csv(r'/Users/pritamkumarsaha/Downloads/Python Datasets/House_price_pred/train.csv')
df.head()


# In[31]:


df2 = df[["KitchenQual","BldgType"]]


# In[32]:


le = LabelEncoder()


# In[35]:


le.fit_transform(df2["BldgType"])


# In[36]:


df2["BldgType_L_enc"]=le.fit_transform(df2["BldgType"])


# In[38]:


df["BldgType"].value_counts()


# In[39]:


df["KitchenQual"].value_counts()


# In[40]:


""" KitchenQual : kitchen quality
Ex Excellent
Gd Good
TA Typical / Average
Fg Fair
"""


# In[45]:


order_Label = {"Ex":4,'Gd':3,"TA":2,"FA":1}


# In[46]:


df2["KitchenQual_org_enc"]=df2["KitchenQual"].map(order_Label)


# In[47]:


df2


# In[ ]:




