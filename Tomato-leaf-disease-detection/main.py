import os
import json
import streamlit as st
import google.generativeai as gen_ai
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Tomato Disease Detector",
    page_icon="🌱",
    layout="centered"
)

# Set up Google Gemini-Pro AI model
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
gen_ai.configure(api_key="AIzaSyCcXtV2jaL4DVoDGreVMZMkRdA0mPuf870")
chat_model = gen_ai.GenerativeModel("gemini-2.5-flash")

# Set up the tomato disease classification model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = 'alexnet_tomato_disease_classification.pth'

image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load model
@st.cache_resource
def load_model():
    alexnet = models.alexnet(pretrained=False)
    alexnet.classifier[6] = nn.Linear(4096, 8)
    alexnet.load_state_dict(torch.load(model_path, map_location=device))
    alexnet = alexnet.to(device)
    alexnet.eval()
    return alexnet

model = load_model()

# Class names for tomato diseases
class_names = ['Early_Blight', 'Healthy', 'Late_Blight', 'Leaf_Miner', 
               'Magnesium_Deficiency', 'Nitrogen_Deficiency', 
               'Potassium_Deficiency', 'Spotted_with_Virus']

# Function to predict the class of an uploaded image
def predict_image(image, model):
    image = image_transforms(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    predicted_class = class_names[predicted.item()]
    return predicted_class

# Function to assess disease and suggest treatment
def assess_tomato_disease(predicted_class):
    disease_info = {
        "Early_Blight": {
            "emergency_level": "Medium",
            "action": "Apply fungicides and remove affected leaves. Improve air circulation.",
            "origin": "Caused by the fungus Alternaria solani.",
            "description": "Early blight is a common fungal disease that affects tomatoes. It causes dark spots with concentric rings on leaves, which can lead to defoliation and reduced yield."
        },
        "Healthy": {
            "emergency_level": "None",
            "action": "No action needed. Maintain good growing conditions.",
            "origin": "Healthy plant.",
            "description": "The plant is healthy and shows no signs of disease."
        },
        "Late_Blight": {
            "emergency_level": "High",
            "action": "Apply fungicides immediately. Remove and destroy affected plants.",
            "origin": "Caused by the fungus Phytophthora infestans.",
            "description": "Late blight is a serious fungal disease that can quickly destroy tomato plants. It causes grayish-green spots on leaves that turn brown, and white mold may appear."
        },
        "Leaf_Miner": {
            "emergency_level": "Low",
            "action": "Use insecticides or natural predators. Remove affected leaves.",
            "origin": "Caused by larvae of various insects.",
            "description": "Leaf miners are insects whose larvae tunnel inside leaves, creating visible trails. They can reduce photosynthesis but are rarely fatal."
        },
        "Magnesium_Deficiency": {
            "emergency_level": "Low",
            "action": "Apply Epsom salt or magnesium-rich fertilizer.",
            "origin": "Lack of magnesium in the soil.",
            "description": "Magnesium deficiency causes yellowing between leaf veins, starting with older leaves."
        },
        "Nitrogen_Deficiency": {
            "emergency_level": "Low",
            "action": "Apply nitrogen-rich fertilizer.",
            "origin": "Lack of nitrogen in the soil.",
            "description": "Nitrogen deficiency causes overall yellowing of leaves, starting with older leaves, and stunted growth."
        },
        "Potassium_Deficiency": {
            "emergency_level": "Low",
            "action": "Apply potassium-rich fertilizer.",
            "origin": "Lack of potassium in the soil.",
            "description": "Potassium deficiency causes brown scorching and curling of leaf tips, and poor fruit development."
        },
        "Spotted_with_Virus": {
            "emergency_level": "High",
            "action": "Remove and destroy affected plants. Control insect vectors.",
            "origin": "Caused by various viruses, often spread by insects.",
            "description": "Viral diseases cause mosaic patterns, ringspots, or stunting. There is no cure, so prevention is key."
        }
    }
    return disease_info.get(predicted_class, {
        "emergency_level": "Unknown",
        "action": "Consult a plant pathologist.",
        "origin": "Unknown",
        "description": "No information available."
    })

# Main app
st.title("🌱 Tomato Leaf Disease Detector")
st.write("Upload an image of a tomato leaf to detect diseases and get treatment recommendations.")

# Create tabs for different functionalities
tab1, tab2, tab3 = st.tabs(["Disease Detection", "Plant Health Analyzer", "Chatbot"])

with tab1:
    st.header("Tomato Disease Detection")
    uploaded_file = st.file_uploader("Choose a tomato leaf image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        if st.button("Analyze Disease"):
            with st.spinner("Analyzing..."):
                predicted_class = predict_image(image, model)
                assessment = assess_tomato_disease(predicted_class)
                
                st.success(f"**Prediction:** {predicted_class}")
                st.info(f"**Emergency Level:** {assessment['emergency_level']}")
                st.write(f"**Recommended Action:** {assessment['action']}")
                st.write(f"**Description:** {assessment['description']}")

with tab2:
    st.header("Plant Health Analyzer")
    st.write("Answer these questions about your plant's health:")
    
    # Simple questionnaire without the HTML component
    questions = [
        "Do the leaves have dark spots with concentric rings?",
        "Are the leaves turning yellow?",
        "Are there any whiteflies or insects on the plant?",
        "Is the plant showing signs of wilting?",
        "Are the fruits developing dark, sunken lesions?",
        "Are the leaves curling?",
        "Is there mold or powdery mildew on the leaves?",
        "Are the leaves showing purple or reddish discoloration?",
        "Are the leaves with small holes or tunnels?",
        "Is the plant growth stunted?"
    ]
    
    scores = []
    for i, question in enumerate(questions):
        score = st.slider(question, 0, 9, 0, key=f"q{i}")
        scores.append(score)
    
    if st.button("Analyze Plant Health"):
        total_score = sum(scores)
        max_score = 9 * len(questions)
        percentage = (total_score / max_score) * 100
        
        if percentage < 20:
            st.success("Your plant is healthy! No significant issues detected.")
        elif percentage < 40:
            st.info("Your plant has mild issues. Monitor closely.")
        elif percentage < 60:
            st.warning("Your plant has moderate issues. Consider treatment.")
        elif percentage < 80:
            st.error("Your plant has serious issues. Immediate action needed.")
        else:
            st.error("Your plant is in critical condition. Urgent care required.")
            
        st.write(f"**Health Issue:** {percentage:.1f}%")

with tab3:
    st.header("Plant Health Chatbot")
    st.write("Ask questions about tomato plant diseases and treatments:")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # React to user input
    if prompt := st.chat_input("What would you like to know about tomato plants?"):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Get AI response
        try:
            response = chat_model.generate_content(prompt)
            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(response.text)
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": response.text})
        except Exception as e:
            st.error(f"Error communicating with the chatbot: {str(e)}")