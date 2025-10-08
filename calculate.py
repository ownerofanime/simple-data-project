import pandas as pd
import matplotlib as plt
import sklearn.linear_model as LinearRegression
import sklearn.model_selection as train_test_split

#importing the file itself
dataset = pd.read_csv('Housing.csv')

#1 Basic statistical analysis
print(dataset.columns)
print('\n Basic Statistics')
print(dataset.describe())
print(dataset.info())
print(dataset.head())

#analysis on each of the avarages
print('\n average price by number of bedrooms:')
print(dataset.groupby('bedrooms')['price'].mean().round(2))

print('\n average price by number of Area: ')
print(dataset.groupby('area')['price'].mean().round(2))

print('\n average price by number of bathrooms:')
print(dataset.groupby('bathrooms')['price'].mean().round(2))

print('\n average price based on number of stories: ')
print(dataset.groupby('price')['stories'].mean().round(2))

print('\n average price based on the number of guestroom there is: ')
print(dataset.groupby('price')['guestroom'].mean().round(2))

print('\n average price based on parking area of the house: ')
print(dataset.groupby('price')['parking'].mean().round(2))

#linear regression analysis prediction of prices based on area of housing:

X = dataset['price']
y = dataset['area']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.3, random_state= 42)

model = LinearRegression()
model.fit(X_train, y_train)
