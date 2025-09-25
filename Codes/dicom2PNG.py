import pydicom
from PIL import Image
import os
from tqdm.auto import tqdm

def dicom_to_16bit_png(dicom_folder, output_folder):
    # Get a list of all DICOM files in the input folder
    dicom_files = [f for f in os.listdir(dicom_folder) if f.endswith('.dic')]

    # Process each DICOM file and save as 16-bit PNG
    for dicom_file in tqdm(dicom_files):
        dicom_path = os.path.join(dicom_folder, dicom_file)
        ds = pydicom.dcmread(dicom_path)
        pixel_array = ds.pixel_array

        # Convert to 16-bit unsigned integer (0-65535 range)
        pixel_array = (pixel_array / pixel_array.max()) * 65535
        pixel_array = pixel_array.astype('uint16')

        # Create the PIL image and save as PNG
        image = Image.fromarray(pixel_array, mode='I;16')
        output_file = os.path.splitext(dicom_file)[0] + '.png'
        output_path = os.path.join(output_folder, output_file)
        image.save(output_path)

if __name__ == "__main__":
    # Set your DICOM input folder and 16-bit JPEG output folder here
    input_folder = r"D:\YOLO new\Rib_Dicom"
    output_folder = r"D:\YOLO new\Rib_PNG"

    dicom_to_16bit_png(input_folder, output_folder)
