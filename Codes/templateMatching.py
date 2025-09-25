import os
import pydicom
import cv2
import numpy as np
import gzip
from tqdm.auto import tqdm
import io

def rotate_image(image, angle):
    # Rotate the image by the specified angle
    rows, cols = image.shape
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    rotated_image = cv2.warpAffine(image, M, (cols, rows))
    return rotated_image

def decompress_dicom(dicom_path):
    with open(dicom_path, 'rb') as file:
        dicom_bytes = file.read()

    try:
        # Try to decode as GZIP
        decompressed_bytes = gzip.decompress(dicom_bytes)
    except gzip.BadGzipFile:
        # If not GZIP, assume it's uncompressed and use the original bytes
        decompressed_bytes = dicom_bytes

    dicom_data = pydicom.dcmread(io.BytesIO(decompressed_bytes), force=True)
    return dicom_data

def compress_dicom(dicom_data, output_path):
    # Save the DICOM dataset as bytes
    dicom_bytes = dicom_data.encode().tobytes()

    # Compress the DICOM bytes using gzip
    compressed_bytes = gzip.compress(dicom_bytes)

    # Write the compressed bytes to the output file
    with open(output_path, 'wb') as file:
        file.write(compressed_bytes)
        
def correct_orientation_using_feature_matching(template_path, dicom_folder, output_folder):
    # Create ORB detector
    orb = cv2.ORB_create()

    # Read the template DICOM image
    template_dicom = decompress_dicom(template_path)
    template_image = template_dicom.pixel_array.astype(np.uint8)

    # Find keypoints and descriptors with ORB for the template
    template_keypoints, template_descriptors = orb.detectAndCompute(template_image, None)

    # Iterate through each DICOM file in the folder
    for filename in tqdm(os.listdir(dicom_folder)):
        if filename.endswith(".dic"):
            dicom_path = os.path.join(dicom_folder, filename)

            # Read the compressed DICOM image and decompress it
            dicom_data = decompress_dicom(dicom_path)
            dicom_image = dicom_data.pixel_array.astype(np.uint8)

            # Find keypoints and descriptors in the DICOM image
            dicom_keypoints, dicom_descriptors = orb.detectAndCompute(dicom_image, None)

            # Create BFMatcher (Brute-Force Matcher)
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

            # Match descriptors
            matches = bf.match(template_descriptors, dicom_descriptors)

            # Sort them based on distance
            matches = sorted(matches, key=lambda x: x.distance)

            # Extract matched keypoints
            template_points = np.float32([template_keypoints[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dicom_points = np.float32([dicom_keypoints[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

            # Find the transformation matrix
            M, _ = cv2.findHomography(template_points, dicom_points, cv2.RANSAC)

            # Get the rotation angle from the transformation matrix
            angle_rad = np.arctan2(M[1, 0], M[0, 0])
            angle_deg = np.degrees(angle_rad)

            # Rotate the image to correct orientation
            rotated_image = rotate_image(dicom_image, angle_deg)

            # Save the corrected image as a new DICOM file
            corrected_dicom_data = dicom_data.copy()
            corrected_dicom_data.PixelData = rotated_image.tobytes()
            corrected_dicom_data.RescaleIntercept = 0  # Reset the RescaleIntercept
            corrected_dicom_data.RescaleSlope = 1.0   # Reset the RescaleSlope

            # Compress the DICOM data before saving
            output_path = os.path.join(output_folder, filename.replace('.dic', '_corrected_feature_matching.dic'))
            compress_dicom(corrected_dicom_data, output_path)

# Example usage
template_path = "E:/Orientation 2024/Template matching/Data/Template/1.2.392.200036.9125.4.0.454019725.77159024.1175397658.dic"
dicom_folder = "E:/Orientation 2024/Template matching/Data/Sample oriented"
output_folder = "E:/Orientation 2024/Template matching/Data/Model oriented"

# Apply the orientation correction using feature matching
correct_orientation_using_feature_matching(template_path, dicom_folder, output_folder)
