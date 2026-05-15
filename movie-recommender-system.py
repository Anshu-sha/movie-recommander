import numpy as np;
import pandas as pd;
import nltk
import ast
import pickle
import sklearn


movies=pd.read_csv('tmdb_5000_movies.csv')
credits=pd.read_csv('tmdb_5000_credits.csv')

movies=movies.merge(credits,on='title')

movies=movies[['movie_id','title','overview','genres','keywords','cast','crew']]

#check null in movie
movies.isnull().sum() #Returns the total count of null (missing or NaN) values for each column in the movies DataFrame.
#drop rows with any null values
movies.dropna(inplace=True) #  Permanently removes any row that contains at least one null value from the movies DataFrame.
#check duplicate data
movies.duplicated().sum()
# create a helper fun
def convert(obj):
    l=[]
    for i in ast.literal_eval(obj):
        l.append(i['name'])
    return l

movies['genres']=movies['genres'].apply(convert)
movies['keywords']=movies['keywords'].apply(convert)

#function for get first three cast from movie
def convertCast3(obj):
    l=[]
    counter=0
    for i in ast.literal_eval(obj):
        if counter!=3:
            l.append(i['name']) #append first three cast values from movie
            counter+=1
        else:
            break
    return l
movies['cast']=movies['cast'].apply(convertCast3)

def fetchDirector(obj):
    l=[]
    for i in ast.literal_eval(obj):
        if i['job']=='Director':
            l.append(i['name']) #append first three cast values from movie
            break
    return l
movies['crew']=movies['crew'].apply(fetchDirector)

#convert overview in str
movies['overview']=movies['overview'].apply(lambda x:x.split())
movies['genres']=movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])
movies['keywords']=movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew']=movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast']=movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])

#create a new tags colum
movies['tags']=movies['overview']+ movies['genres']+ movies['keywords']+movies['crew']+movies['cast']

#create new list using movie_id, title and tags column
new_df=movies[['movie_id','title','tags']]
new_df['tags']=new_df['tags'].apply(lambda x:" ".join(x)) #conversion new_df list to string

#convert it to lower case
new_df['tags']=new_df['tags'].apply(lambda x:x.lower())

#apply staming technic ['love','loves','loving'] --> love
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()
def stem(text):
    y=[]
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)

new_df['tags']=new_df['tags'].apply(stem)

#Text vecterization--------------
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=5000,stop_words="english")

vectors=cv.fit_transform(new_df['tags']).toarray() # make each movie in vector (4806, 5000) vector->4806 and words in each movie 5000
cv.get_feature_names_out() #see vectors using get_feature_names_out() function

#calculate uclidians distance cosine distance between vectors 
from sklearn.metrics.pairwise import cosine_similarity
similarity=cosine_similarity(vectors) #every movie distance to 4806 movies
def recommend(movie):
    movie_index=new_df[new_df['title']==movie].index[0]
    distances=similarity[movie_index]
    movies_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
    
    for i in movies_list:
        print(new_df.iloc[i[0]].title)
        #print five recommanded movies

recommend('Batman Begins')

f = open('Movie_dict.pkl','wb')
pickle.dump(new_df.to_dict(), f)
f.close()

with open('similarity.pkl', 'wb') as f:
    pickle.dump(similarity, f)
