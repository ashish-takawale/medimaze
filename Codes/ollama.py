import time
from langchain_ollama import OllamaLLM

# Initialize the model
model = OllamaLLM(model="gemma2:27b")

# Inputs
input1 = """You are a Technician helper at hospital, Patients will come for getting their medical imaging to be done. some of the patients already know which part xray, MRI or CT is to be done and some of them do not. For the ones who don't know what imaging is to be done or what body part, you will help to diagnose and tell which body part and what imaging needs to be done. The technician available there will input the query. After that,according to the input, instructions should be given to the technician about which protocol to do, what procedure to follow (how the patient should lay, what machine protocols are to be used, and  what everything required).Your answer should only have instructions, protocol. Your template must be like 1. Protocol (Bladder or stomach scan, any CT, X-ray, MRI, MRCP or any other normal scans), 2. Patient Positioning, 3. Planning(axial, coronal, sagittal, 3D etc.), 4. Sequences with planning (for example-T1, T1 weighted,T1 Sagittal weighted, T2 heavily weighted, GRE, in-phase or out-of-phase, 3D MPR, CISS, STIR, DWI, T2, FIESTA, 3D, 2D, breathe hold etc.) 5. Image parameters (slice thickness, slice gap, field of view, matrix, etc.) and 6. Contrast and its types( Oral, IV, Rectal contrast with dosage) if needed, 7. additional information."""
input2 = """MRI Brain"""

# Start timing
start_time = time.time()

# Invoke the model
result = model.invoke(input=input1 + input2)

# End timing
end_time = time.time()

# Print the result and the time taken
print(result)
print(f"Time taken: {end_time - start_time} seconds")
