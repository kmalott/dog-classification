import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import gradio as gr
import onnxruntime

with open('./deployment/labels.txt', 'r') as file:
    content = file.read()
    labels = content.split('\n')

session = onnxruntime.InferenceSession(
    "./deployment/model/ex_model.onnx", providers=["CPUExecutionProvider"]
)

def classify(inp):
    inp = transforms.ToTensor()(inp).unsqueeze(0)
    inp = transforms.functional.center_crop(inp, [128, 128])
    x = np.array(inp)
    prediction = session.run(None, {"x": np.array(x)})[0][0]
    probs = torch.nn.functional.softmax(torch.Tensor(prediction), dim=0)
    confidences = {labels[i]: float(probs[i]) for i in range(9)}
    return confidences


desc = "This model was trained to classify 9 dog breeds: Beagle, Border Collie, Boxer, Chihuahua, Cocker Spaniel, Golden Retriever, Pug, Rottweiler, and Standard Poodle."
demo = gr.Interface(
    fn=classify, 
    inputs=gr.Image(), 
    outputs=gr.Label(num_top_classes=3),
    title="Classify Dog Breed",
    description=desc,
)
demo.launch()