import streamlit as st
from tensorflow.keras.models import load_model
from skimage.io import imread
from skimage.transform import resize
import pandas as pd
import numpy as np
from PIL import Image

model=load_model("flower_model.keras")
st.title("FLOWER PREDICTION")
upload_file=st.file_uploader("Choose an images")
if upload_file:
    image=Image.open(upload_file)
    st.image(image,caption="Uploaded Image")
    image=imread(upload_file)
    image_re=resize(image,(150,150,3))
    image_re=np.expand_dims(image_re,axis=0)
prediction=st.button("PREDICT")
if prediction:
    result=model.predict(image_re)
    folders=['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
    st.write("THE PREDICTED FLOWER IS:",folders[result.argmax()])


