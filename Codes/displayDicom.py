import pydicom
import matplotlib.pyplot as plt

def display_dicom_file(file_path):
    # Read the DICOM file
    dicom_data = pydicom.dcmread(file_path)

    # Get pixel data from DICOM file
    pixel_array = dicom_data.pixel_array

    # Display the image
    plt.imshow(pixel_array, cmap=plt.cm.bone)
    plt.title('DICOM Image')
    plt.show()

# Replace 'path/to/your/file.dcm' with the actual path to your DICOM file
dicom_file_path = 'C:/Users/Krsnaa/Desktop/Testing/1.2.392.200036.9125.2.1129015702637.64864403276.36241/1.2.392.200036.9125.3.1129015702637.64864403276.36242/1.2.392.200036.9125.4.0.437194510.6380144.1175397658.dic'
display_dicom_file(dicom_file_path)
