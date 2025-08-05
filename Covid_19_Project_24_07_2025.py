#!/usr/bin/env python
# coding: utf-8

# **Dataset URL:** https://drive.google.com/file/d/1ns0PePYmioq6AJDGWb2VuW6VU0SCklO2/view?usp=sharing

# In[1]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


# In[2]:


df = pd.read_csv('/content/Covid_19_Clean_Complete (2).csv')
df


# **Province/State:** The specific state or province within a country.
# 
# **Country/Region:** The name of the country where COVID-19 cases were reported.
# 
# **Lat:** Latitude of the country.
# 
# **Long:** Longitude of the country.
# 
# **Date:** Date on which the data was recorded.
# 
# **Confirmed:** The number of confirmed COVID-19 cases.
# 
# **Deaths:** The number of people who dies due to COVID-19.
# 
# **Recovered:** The number of people who recovered from COVID-19.
# 
# **Active:** Current active cases till that date.
# 
# **WHO REGION:** The WHO area that covers the specific country.

# In[3]:


df.info()


# In[4]:


# Use rename fxn and rename the Province/State column as State
# and Country/Region as Country

# Also get the count of all the dates in date column.
# Also find the min and max date.

df.rename(columns={
    'Province/State' : 'State',
    'Country/Region' : 'Country'
},inplace=True)


# In[5]:


df


# In[6]:


df['Date'].value_counts()


# In[7]:


df['Date'].min()


# In[8]:


df['Date'].max()


# In[9]:


# Select all the confirmed cases with respect to date and store it in a new dataframe
# Create a line plot for this new data frame
# In x store  Dates
# In y store Confirmed Cases

confirmed_cases = df.groupby(['Date'])['Confirmed'].sum().reset_index()
confirmed_cases


# In[13]:


plt.style.use('dark_background')
plt.figure(figsize=(20,8))
sns.lineplot(data=confirmed_cases,x='Date',y='Confirmed')
plt.xlabel('Date')
plt.ylabel('Confirmed')
plt.xticks(rotation=45)
plt.show()


# In[20]:


# Deaths	Recovered	Active
# Plot the data for above 3 columns
# First create a dataframe and then plot the graph.


# In[23]:


new_df = df.groupby(['Date'])[['Deaths','Recovered','Active']].sum().reset_index()
new_df


# In[24]:


plt.figure(figsize=(20,8))
sns.lineplot(data=new_df,x='Date',y='Deaths')
plt.xlabel('Date')
plt.ylabel('Number of Deaths')
plt.show()


# In[25]:


# Randomly Selecting 3 countries:
# India
# US
# China
# Create 3 new data frame for all these countries.
# And then select confirmed cases, active cases, deaths, recorved with respect to date.


# In[29]:


country_US = df[df['Country']=='US']
country_US

country_INDIA = df[df['Country']=='India']

country_CHINA = df[df['Country']=='China']


# In[30]:


country_US  = country_US.groupby(['Date'])[['Confirmed','Deaths','Recovered','Active']].sum().reset_index()
country_INDIA  = country_INDIA.groupby(['Date'])[['Confirmed','Deaths','Recovered','Active']].sum().reset_index()
country_CHINA  = country_CHINA.groupby(['Date'])[['Confirmed','Deaths','Recovered','Active']].sum().reset_index()


# In[31]:


country_INDIA


# In[32]:


plt.figure(figsize=(20,5))

sns.pointplot(data=country_US,x='Date',y='Confirmed',color='Red')
sns.pointplot(data=country_INDIA,x='Date',y='Confirmed',color='Blue')
sns.pointplot(data=country_CHINA,x='Date',y='Confirmed',color='Yellow')

plt.xlabel('Dates')
plt.ylabel('Confirmed Cases')
plt.show()


# In[36]:


# Create the plot for number of people died during covid 19 from these 3 countries (US, India, CHINA)
plt.figure(figsize=(20,5))

sns.pointplot(data=country_US,x='Date',y='Deaths',color='Red')
sns.pointplot(data=country_INDIA,x='Date',y='Deaths',color='Blue')
sns.pointplot(data=country_CHINA,x='Date',y='Deaths',color='Yellow')

plt.xlabel('Dates')
plt.ylabel('Number of Deaths')
plt.show()


# # **Model Building**

# In[37]:


'''
Facebook Prophet is a time series forecasting tool developed via Facebook that's designed to be easy
to use and effective for a wide range of time series data. It's particularly useful for data that has strong
seasonal effects (like daily or weekly patterns) and includs important dates or events that can impact the forecast.
'''


# In[38]:


# y(t) = g(t) + s(t) + h(t) + Et

# g(t) = Trend
# s(t) = Seasonality
# h(t) = Holiday/Events
# E(t) = Error term


# In[39]:


# !pip install prophet  If using jupyter notebook uncomment it and run it.


# In[40]:


from prophet import Prophet
# It takes two columns
# ds: date
# y: Target variable


# In[42]:


# The column names must be ds and y (It's mandatory)
confirmed_cases.columns = ['ds','y']


# In[43]:


confirmed_cases


# In[44]:


model = Prophet()


# In[46]:


model.fit(confirmed_cases)


# In[47]:


future_pred = model.make_future_dataframe(periods=7) # Passing weekly data. (period=7)
forecasted = model.predict(future_pred)
forecasted


# In[48]:


# ds:
# This column contains the dates for which prediction have been made. It stands for "date stamp".

# yhat:
# This contains all the predicted values (forecast) for the given data in ds column.
# It reprents model's best estimate for that point in time.

# yhat_upper:
# This column represents the upper bound of the predicted values, which indicates the higher end of the
# confidence intervel.
# It suggests that the actual value is unlikely to exceed this amount, giving you an idea of the prediction's uncertainity.

# yhat_lower:
# This column represents the lower bound of predicted value.
# It suggests that the actual values is unlikely to be lower than this amount.


# yhat = 250
# yhat_upper = 265
# yhat_lower = 230


# In[49]:


forecasted[['yhat_lower','yhat','yhat_upper']]


# In[51]:


with plt.style.context('default'):
    model.plot(forecasted)
    plt.show()


# In[52]:


# Homework:
# Forecasting for number of people died during covid-19


# In[53]:


import plotly


# In[54]:


import plotly.express as px


# In[59]:


world = df.groupby(['Country'])[['Confirmed','Deaths','Active','Recovered']].sum().reset_index()
world


# In[ ]:





# In[64]:


figure = px.choropleth(world,locations='Country',locationmode='country names',color='Deaths',hover_name='Country',range_color=[15000,100000])
figure.show()


# In[ ]:


# Importing Plotly Express to create interactive visualizations
import plotly.express as px

# Creating a choropleth map to show the number of deaths per country
figure = px.choropleth(
    world,                    # This is our DataFrame that contains the data
    locations='Country',      # We are using the 'Country' column to find locations
    locationmode='country names',  # We're using full country names instead of country codes like 'IND' or 'USA'
    color='Deaths',           # This column determines how dark or light each country appears (based on number of deaths)
    hover_name='Country',     # When we hover over a country, its name will be shown
    range_color=[15000,100000]  # We're setting the color scale range — 15,000 as the lightest, 100,000 as the darkest
)

# Displaying the interactive map
figure.show()

